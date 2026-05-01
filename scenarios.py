from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risk import VarResult, parametric_var


@dataclass(frozen=True)
class StressScenarioResult:
    name: str
    shocked_return: float
    dollar_impact: float


def apply_named_shocks(
    weights: np.ndarray,
    portfolio_value: float,
    tickers: list[str],
) -> list[StressScenarioResult]:
    shock_definitions: dict[str, dict[str, float]] = {
        "2008 Shock": {"AAPL": -0.08, "GOOGL": -0.07, "MSFT": -0.06},
        "Tech Drawdown": {ticker: -0.10 for ticker in tickers},
    }

    results: list[StressScenarioResult] = []
    for scenario_name, scenario_shocks in shock_definitions.items():
        ordered_shocks = np.array([scenario_shocks[ticker] for ticker in tickers], dtype=float)
        portfolio_return = float(np.asarray(weights, dtype=float) @ ordered_shocks)
        results.append(
            StressScenarioResult(
                name=scenario_name,
                shocked_return=portfolio_return,
                dollar_impact=portfolio_return * portfolio_value,
            )
        )

    return results


def correlation_spike_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence_level: float,
    portfolio_value: float,
    forced_correlation: float = 0.85,
) -> VarResult:
    return parametric_var(
        returns=returns,
        weights=weights,
        confidence_level=confidence_level,
        portfolio_value=portfolio_value,
        correlation_override=forced_correlation,
    )