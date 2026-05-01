from __future__ import annotations

from typing import Iterable

import pandas as pd

from config import DEFAULT_CONFIG, RiskEngineConfig
from data import DataIngestionError, MarketDataFetcher
from risk import (
    VarResult,
    compute_portfolio_returns,
    historical_var,
    monte_carlo_var,
    parametric_var,
    rolling_var_backtest,
)
from scenarios import apply_named_shocks, correlation_spike_var


def build_risk_summary(returns: pd.DataFrame, config: RiskEngineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    portfolio_returns = compute_portfolio_returns(returns, config.weight_array)
    rows: list[dict[str, float | str | None]] = []

    for confidence_level in config.confidence_levels:
        historical = historical_var(portfolio_returns, confidence_level, config.portfolio_value)
        parametric = parametric_var(returns, config.weight_array, confidence_level, config.portfolio_value)
        monte_carlo = monte_carlo_var(
            returns,
            config.weight_array,
            confidence_level,
            config.portfolio_value,
            simulations=config.monte_carlo_simulations,
        )

        rows.extend(
            [
                _var_row("Historical", historical),
                _var_row("Parametric", parametric),
                _var_row("Monte Carlo", monte_carlo),
            ]
        )

    summary = pd.DataFrame(rows)
    summary["Confidence"] = summary["Confidence"].map(lambda value: f"{value:.0%}")
    return summary


def build_stress_summary(config: RiskEngineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    scenario_results = apply_named_shocks(config.weight_array, config.portfolio_value, list(config.tickers))
    rows = [
        {
            "Scenario": result.name,
            "Portfolio Return": result.shocked_return,
            "Dollar Impact": result.dollar_impact,
        }
        for result in scenario_results
    ]
    return pd.DataFrame(rows)


def build_correlation_scenario_summary(
    returns: pd.DataFrame,
    config: RiskEngineConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    for confidence_level in config.confidence_levels:
        base = parametric_var(returns, config.weight_array, confidence_level, config.portfolio_value)
        shocked = correlation_spike_var(
            returns,
            config.weight_array,
            confidence_level,
            config.portfolio_value,
            forced_correlation=config.correlation_spike_level,
        )
        rows.append(
            {
                "Confidence": f"{confidence_level:.0%}",
                "Base Parametric VaR": base.var_dollar,
                "Correlation Spike VaR": shocked.var_dollar,
                "Delta": shocked.var_dollar - base.var_dollar,
                "Forced Correlation": config.correlation_spike_level,
            }
        )

    return pd.DataFrame(rows)


def build_backtest_summary(returns: pd.DataFrame, config: RiskEngineConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    results = [
        rolling_var_backtest(
            returns,
            config.weight_array,
            config.portfolio_value,
            confidence_level=0.95,
            window=config.backtest_window,
            method="historical",
        ),
        rolling_var_backtest(
            returns,
            config.weight_array,
            config.portfolio_value,
            confidence_level=0.95,
            window=config.backtest_window,
            method="parametric",
        ),
    ]

    rows = [
        {
            "Method": result.method,
            "Window": result.window,
            "Observations": result.observations,
            "Breaches": result.breaches,
            "Actual Breach Rate": result.breach_rate,
            "Expected Breach Rate": result.expected_breach_rate,
        }
        for result in results
    ]
    return pd.DataFrame(rows)


def main() -> None:
    config = DEFAULT_CONFIG

    try:
        returns = MarketDataFetcher(list(config.tickers), lookback_years=config.lookback_years).fetch_log_returns()
    except DataIngestionError as error:
        raise SystemExit(f"Data ingestion failed: {error}") from error

    pd.set_option("display.float_format", lambda value: f"{value:,.4f}")

    risk_summary = build_risk_summary(returns, config)
    stress_summary = build_stress_summary(config)
    correlation_summary = build_correlation_scenario_summary(returns, config)
    backtest_summary = build_backtest_summary(returns, config)

    print("\nRISK SUMMARY")
    print(
        _format_table(
            risk_summary,
            percent_columns={"VaR Return", "CVaR Return"},
            currency_columns={"VaR Dollar", "CVaR Dollar"},
        )
    )

    print("\nSTRESS TEST SUMMARY")
    print(_format_table(stress_summary, percent_columns={"Portfolio Return"}, currency_columns={"Dollar Impact"}))

    print("\nCORRELATION SPIKE SCENARIO")
    print(
        _format_table(
            correlation_summary,
            percent_columns={"Forced Correlation"},
            currency_columns={"Base Parametric VaR", "Correlation Spike VaR", "Delta"},
        )
    )

    print("\nROLLING VAR BACKTEST (95%)")
    print(_format_table(backtest_summary, percent_columns={"Actual Breach Rate", "Expected Breach Rate"}, currency_columns=set()))


def _var_row(method: str, result: VarResult) -> dict[str, float | str | None]:
    return {
        "Method": method,
        "Confidence": result.confidence_level,
        "VaR Return": result.var_return,
        "VaR Dollar": result.var_dollar,
        "CVaR Return": result.expected_shortfall_return,
        "CVaR Dollar": result.expected_shortfall_dollar,
    }


def _format_table(
    frame: pd.DataFrame,
    percent_columns: Iterable[str],
    currency_columns: Iterable[str],
) -> pd.DataFrame:
    formatted = frame.copy()

    for column in percent_columns:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(_format_percent)

    for column in currency_columns:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(_format_currency)

    return formatted


def _format_percent(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:.2%}"


def _format_currency(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"${value:,.0f}"


if __name__ == "__main__":
    main()