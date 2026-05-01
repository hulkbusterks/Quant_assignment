from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal, cast

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class VarResult:
    confidence_level: float
    var_return: float
    var_dollar: float
    expected_shortfall_return: float | None = None
    expected_shortfall_dollar: float | None = None


@dataclass(frozen=True)
class BacktestResult:
    method: str
    confidence_level: float
    window: int
    observations: int
    breaches: int
    breach_rate: float
    expected_breach_rate: float


def compute_portfolio_returns(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    aligned_weights = _validate_weights(weights, returns.shape[1])
    portfolio_returns = returns.to_numpy() @ aligned_weights
    return pd.Series(portfolio_returns, index=returns.index, name="portfolio_return")


def historical_var(
    portfolio_returns: pd.Series,
    confidence_level: float,
    portfolio_value: float,
) -> VarResult:
    tail_probability = 1.0 - confidence_level
    quantile_return = float(np.quantile(portfolio_returns, tail_probability))
    var_return = -quantile_return
    var_dollar = var_return * portfolio_value
    expected_shortfall_return = _empirical_expected_shortfall(portfolio_returns.to_numpy(), quantile_return)
    return VarResult(
        confidence_level=confidence_level,
        var_return=var_return,
        var_dollar=var_dollar,
        expected_shortfall_return=expected_shortfall_return,
        expected_shortfall_dollar=expected_shortfall_return * portfolio_value,
    )


def parametric_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence_level: float,
    portfolio_value: float,
    correlation_override: float | None = None,
) -> VarResult:
    aligned_weights = _validate_weights(weights, returns.shape[1])
    mean_vector = returns.mean().to_numpy()
    covariance_matrix = returns.cov().to_numpy()

    if correlation_override is not None:
        covariance_matrix = _override_correlation(covariance_matrix, correlation_override)

    portfolio_mean = float(aligned_weights @ mean_vector)
    portfolio_volatility = float(np.sqrt(aligned_weights @ covariance_matrix @ aligned_weights))

    tail_probability = 1.0 - confidence_level
    normal = NormalDist(mu=portfolio_mean, sigma=portfolio_volatility)
    quantile_return = normal.inv_cdf(tail_probability)
    z_score = NormalDist().inv_cdf(tail_probability)
    tail_density = NormalDist().pdf(z_score)

    var_return = -quantile_return
    expected_shortfall_return = (portfolio_volatility * tail_density / tail_probability) - portfolio_mean

    return VarResult(
        confidence_level=confidence_level,
        var_return=var_return,
        var_dollar=var_return * portfolio_value,
        expected_shortfall_return=expected_shortfall_return,
        expected_shortfall_dollar=expected_shortfall_return * portfolio_value,
    )


def monte_carlo_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence_level: float,
    portfolio_value: float,
    simulations: int = 10_000,
    random_seed: int = 42,
) -> VarResult:
    aligned_weights = _validate_weights(weights, returns.shape[1])
    mean_vector = returns.mean().to_numpy()
    covariance_matrix = returns.cov().to_numpy()

    rng = np.random.default_rng(random_seed)
    simulated_asset_returns = rng.multivariate_normal(
        mean=mean_vector,
        cov=covariance_matrix,
        size=simulations,
        method="cholesky",
    )
    simulated_portfolio_returns = simulated_asset_returns @ aligned_weights

    tail_probability = 1.0 - confidence_level
    quantile_return = float(np.quantile(simulated_portfolio_returns, tail_probability))
    var_return = -quantile_return
    expected_shortfall_return = _empirical_expected_shortfall(simulated_portfolio_returns, quantile_return)

    return VarResult(
        confidence_level=confidence_level,
        var_return=var_return,
        var_dollar=var_return * portfolio_value,
        expected_shortfall_return=expected_shortfall_return,
        expected_shortfall_dollar=expected_shortfall_return * portfolio_value,
    )


def rolling_var_backtest(
    returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value: float,
    confidence_level: float = 0.95,
    window: int = 250,
    method: Literal["historical", "parametric"] = "historical",
) -> BacktestResult:
    aligned_weights = _validate_weights(weights, returns.shape[1])
    portfolio_returns = compute_portfolio_returns(returns, aligned_weights)
    breaches = 0
    observations = 0

    for index in range(window, len(returns)):
        window_returns = cast(pd.DataFrame, returns.iloc[index - window : index, :])
        next_day_return = float(portfolio_returns.iloc[index])

        if method == "historical":
            predicted_var_return = historical_var(
                portfolio_returns.iloc[index - window : index],
                confidence_level,
                portfolio_value=1.0,
            ).var_return
        elif method == "parametric":
            predicted_var_return = parametric_var(
                window_returns,
                aligned_weights,
                confidence_level,
                portfolio_value=1.0,
            ).var_return
        else:
            raise ValueError(f"Unsupported backtest method: {method}")

        realized_loss = -next_day_return
        breaches += int(realized_loss > predicted_var_return)
        observations += 1

    if observations == 0:
        raise ValueError("Not enough observations to run the rolling backtest.")

    expected_breach_rate = 1.0 - confidence_level
    return BacktestResult(
        method=method,
        confidence_level=confidence_level,
        window=window,
        observations=observations,
        breaches=breaches,
        breach_rate=breaches / observations,
        expected_breach_rate=expected_breach_rate,
    )


def _validate_weights(weights: np.ndarray, expected_size: int) -> np.ndarray:
    aligned_weights = np.asarray(weights, dtype=float)
    if aligned_weights.shape != (expected_size,):
        raise ValueError(f"Weights must have shape ({expected_size},), received {aligned_weights.shape}")

    if not np.isclose(aligned_weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.0")

    return aligned_weights


def _override_correlation(covariance_matrix: np.ndarray, correlation_level: float) -> np.ndarray:
    if not 0.0 <= correlation_level <= 1.0:
        raise ValueError("Correlation override must be between 0 and 1.")

    volatilities = np.sqrt(np.diag(covariance_matrix))
    correlation_matrix = np.full_like(covariance_matrix, correlation_level)
    np.fill_diagonal(correlation_matrix, 1.0)
    return np.outer(volatilities, volatilities) * correlation_matrix


def _empirical_expected_shortfall(returns: np.ndarray, quantile_return: float) -> float:
    tail_returns = np.asarray(returns, dtype=float)[np.asarray(returns, dtype=float) <= quantile_return]
    if tail_returns.size == 0:
        return -quantile_return
    return -float(tail_returns.mean())