from __future__ import annotations

from html import escape
from typing import cast

import numpy as np
import pandas as pd
import streamlit as st

from config import DEFAULT_CONFIG, RiskEngineConfig
from data import DataIngestionError, MarketDataFetcher
from main import (
    build_backtest_summary,
    build_correlation_scenario_summary,
    build_risk_summary,
    build_stress_summary,
)
from risk import compute_portfolio_returns


st.set_page_config(page_title="Quant Risk Engine", layout="wide")


@st.cache_data(show_spinner=False)
def load_returns(tickers: tuple[str, ...], lookback_years: int) -> pd.DataFrame:
    return MarketDataFetcher(list(tickers), lookback_years=lookback_years).fetch_log_returns()


def main() -> None:
    default_config = DEFAULT_CONFIG

    st.title("Quant Risk Engine")
    st.caption("1-day VaR dashboard for a $1,000,000 AAPL/GOOGL/MSFT portfolio")

    with st.sidebar:
        st.header("Portfolio")
        portfolio_value = st.number_input(
            "Portfolio Value",
            min_value=100_000,
            max_value=100_000_000,
            value=int(default_config.portfolio_value),
            step=100_000,
        )
        weight_inputs = [
            st.number_input(f"{ticker} Weight", min_value=0.0, max_value=1.0, value=float(weight), step=0.01, format="%.2f")
            for ticker, weight in zip(default_config.tickers, default_config.weights)
        ]

        st.header("Data")
        lookback_years = st.slider("Lookback years", min_value=2, max_value=5, value=default_config.lookback_years)
        correlation_spike_level = st.slider(
            "Correlation spike level",
            min_value=0.50,
            max_value=0.99,
            value=float(default_config.correlation_spike_level),
            step=0.01,
        )

    if not np.isclose(sum(weight_inputs), 1.0):
        st.error("Portfolio weights must sum to 1.00.")
        return

    config = RiskEngineConfig(
        tickers=default_config.tickers,
        weights=tuple(weight_inputs),
        portfolio_value=float(portfolio_value),
        confidence_levels=default_config.confidence_levels,
        lookback_years=lookback_years,
        monte_carlo_simulations=default_config.monte_carlo_simulations,
        backtest_window=default_config.backtest_window,
        correlation_spike_level=float(correlation_spike_level),
    )

    st.write(pd.DataFrame({"Ticker": config.tickers, "Weight": [f"{weight:.0%}" for weight in config.weights]}))

    try:
        returns = load_returns(config.tickers, config.lookback_years)
    except DataIngestionError as error:
        st.error(f"Data ingestion failed: {error}")
        return

    portfolio_returns = compute_portfolio_returns(returns, config.weight_array)
    risk_summary = build_risk_summary(returns, config)
    stress_summary = build_stress_summary(config)
    correlation_summary = build_correlation_scenario_summary(returns, config)
    backtest_summary = build_backtest_summary(returns, config)

    latest_return = float(portfolio_returns.iloc[-1])
    annualized_volatility = float(portfolio_returns.std() * np.sqrt(252))
    historical_mask = risk_summary["Method"].eq("Historical")
    var_95_series = cast(pd.Series, risk_summary.loc[historical_mask & risk_summary["Confidence"].eq("95%"), "VaR Dollar"])
    var_99_series = cast(pd.Series, risk_summary.loc[historical_mask & risk_summary["Confidence"].eq("99%"), "VaR Dollar"])
    var_95 = float(var_95_series.iloc[0])
    var_99 = float(var_99_series.iloc[0])

    metric_columns = st.columns(4)
    metric_columns[0].metric("Observations", f"{len(returns):,}")
    metric_columns[1].metric("Latest Daily Return", f"{latest_return:.2%}")
    metric_columns[2].metric("Annualized Volatility", f"{annualized_volatility:.2%}")
    metric_columns[3].metric("Historical VaR 95 / 99", f"${var_95:,.0f} / ${var_99:,.0f}")

    chart_columns = st.columns((1.4, 1))

    with chart_columns[0]:
        st.subheader("Portfolio Return History")
        _render_sparkline_card(
            title="Daily Log Return",
            series=portfolio_returns.tail(252),
            value_format="percent",
            line_color="#1d4ed8",
        )

    with chart_columns[1]:
        st.subheader("Rolling 30-Day Volatility")
        rolling_vol = portfolio_returns.rolling(window=30).std().mul(np.sqrt(252)).dropna()
        _render_sparkline_card(
            title="Annualized Volatility",
            series=rolling_vol.tail(252),
            value_format="percent",
            line_color="#b45309",
        )

    st.subheader("Risk Summary")
    st.dataframe(_format_risk_table(risk_summary), use_container_width=True, hide_index=True)

    st.subheader("Correlation Spike Scenario")
    st.dataframe(_format_correlation_table(correlation_summary), use_container_width=True, hide_index=True)

    lower_columns = st.columns(2)
    with lower_columns[0]:
        st.subheader("Stress Tests")
        st.dataframe(_format_stress_table(stress_summary), use_container_width=True, hide_index=True)

    with lower_columns[1]:
        st.subheader("Rolling VaR Backtest")
        st.dataframe(_format_backtest_table(backtest_summary), use_container_width=True, hide_index=True)

    st.subheader("How To Read These Metrics")
    explanation_columns = st.columns(2)

    with explanation_columns[0]:
        st.markdown(
            """
            **What the dashboard is showing**

            - **Historical / Parametric / Monte Carlo VaR**: estimated 1-day loss thresholds. A 95% VaR of \\$25k means the model expects losses to exceed \\$25k on about 5% of normal trading days.
            - **CVaR**: the average loss once the VaR threshold has already been breached. This is a tail-severity metric, not just a cutoff.
            - **Stress Tests**: deterministic shock scenarios. These are not probabilities; they answer "what happens if this shock occurs?"
            - **Correlation Spike Scenario**: shows how much diversification benefit disappears when cross-asset correlations jump.
            - **Rolling Backtest**: compares predicted VaR to realized next-day losses. If breaches are materially above the expected rate, the model is underestimating risk.
            """
        )

    with explanation_columns[1]:
        st.markdown(
            """
            **Core assumptions and limitations**

            - **Historical VaR** assumes the recent past is a useful guide to the near future. It will miss shocks that do not appear in the lookback window.
            - **Parametric VaR / CVaR** assumes returns are approximately multivariate normal. That is often too optimistic in the tails because real markets exhibit skew, kurtosis, gap risk, and regime shifts.
            - **Monte Carlo VaR** is only as good as the distribution you simulate from. In this app it still uses the empirical mean and covariance under a normal simulation engine, so it inherits many of the same tail limitations.
            - **All 1-day VaR metrics implicitly assume a fairly normal next trading day.** If the next day is an event day, earnings surprise, macro shock, policy announcement, or market dislocation, the reported VaR can be far too low.
            - **Correlation assumptions can fail abruptly.** Assets that look diversified in calm markets often move together during stress, which is why the correlation-spike scenario matters.
            - **Liquidity and execution are ignored.** The metrics do not model slippage, market impact, halted trading, or the inability to rebalance during stress.
            """
        )

    with st.expander("Model assumptions"):
        st.write(
            "Historical VaR uses empirical quantiles, parametric VaR assumes multivariate normal returns, "
            "and Monte Carlo VaR simulates 10,000 scenarios from the empirical mean vector and covariance matrix."
        )
        st.write(f"Confidence levels shown: {', '.join(f'{level:.0%}' for level in config.confidence_levels)}")
        st.write(
            "These metrics are best interpreted as baseline risk for ordinary market conditions, not protection against rare event days. "
            "If tomorrow is fundamentally different from the estimation window, model error will dominate the numbers."
        )


def _format_risk_table(frame: pd.DataFrame) -> pd.DataFrame:
    formatted = frame.copy()
    formatted["VaR Return"] = formatted["VaR Return"].map(lambda value: f"{value:.2%}")
    formatted["VaR Dollar"] = formatted["VaR Dollar"].map(lambda value: f"${value:,.0f}")
    formatted["CVaR Return"] = formatted["CVaR Return"].map(lambda value: "-" if pd.isna(value) else f"{value:.2%}")
    formatted["CVaR Dollar"] = formatted["CVaR Dollar"].map(lambda value: "-" if pd.isna(value) else f"${value:,.0f}")
    return formatted


def _format_stress_table(frame: pd.DataFrame) -> pd.DataFrame:
    formatted = frame.copy()
    formatted["Portfolio Return"] = formatted["Portfolio Return"].map(lambda value: f"{value:.2%}")
    formatted["Dollar Impact"] = formatted["Dollar Impact"].map(lambda value: f"${value:,.0f}")
    return formatted


def _format_backtest_table(frame: pd.DataFrame) -> pd.DataFrame:
    formatted = frame.copy()
    formatted["Actual Breach Rate"] = formatted["Actual Breach Rate"].map(lambda value: f"{value:.2%}")
    formatted["Expected Breach Rate"] = formatted["Expected Breach Rate"].map(lambda value: f"{value:.2%}")
    return formatted


def _format_correlation_table(frame: pd.DataFrame) -> pd.DataFrame:
    formatted = frame.copy()
    formatted["Base Parametric VaR"] = formatted["Base Parametric VaR"].map(lambda value: f"${value:,.0f}")
    formatted["Correlation Spike VaR"] = formatted["Correlation Spike VaR"].map(lambda value: f"${value:,.0f}")
    formatted["Delta"] = formatted["Delta"].map(lambda value: f"${value:,.0f}")
    formatted["Forced Correlation"] = formatted["Forced Correlation"].map(lambda value: f"{value:.0%}")
    return formatted


def _render_sparkline_card(
    title: str,
    series: pd.Series,
    value_format: str,
    line_color: str,
) -> None:
    clean_series = series.dropna().astype(float)
    if clean_series.empty:
        st.info(f"No data available for {title.lower()}.")
        return

    current_value = float(clean_series.iloc[-1])
    minimum = float(clean_series.min())
    maximum = float(clean_series.max())
    spread = maximum - minimum or 1.0

    width = 640
    height = 180
    points: list[str] = []
    for index, value in enumerate(clean_series):
        x_position = 0.0 if len(clean_series) == 1 else index * width / (len(clean_series) - 1)
        normalized = (float(value) - minimum) / spread
        y_position = height - (normalized * (height - 16)) - 8
        points.append(f"{x_position:.1f},{y_position:.1f}")

    fill_points = f"0,{height} {' '.join(points)} {width},{height}"
    line_points = " ".join(points)
    current_label = _format_value(current_value, value_format)
    range_label = f"Range: {_format_value(minimum, value_format)} to {_format_value(maximum, value_format)}"

    st.markdown(
        f"""
        <div style="border:1px solid #dbe2ea;border-radius:14px;padding:16px 18px;background:#fbfdff;">
          <div style="display:flex;justify-content:space-between;align-items:flex-end;margin-bottom:10px;gap:12px;">
            <div>
              <div style="font-size:0.92rem;color:#5b6470;">{escape(title)}</div>
              <div style="font-size:1.5rem;font-weight:700;color:#0f172a;">{escape(current_label)}</div>
            </div>
            <div style="font-size:0.85rem;color:#6b7280;">{escape(range_label)}</div>
          </div>
          <svg viewBox="0 0 {width} {height}" width="100%" height="180" role="img" aria-label="{escape(title)} trend">
            <polyline points="0,{height - 8} {width},{height - 8}" fill="none" stroke="#d4dbe5" stroke-width="1" />
            <polygon points="{fill_points}" fill="{line_color}" opacity="0.10"></polygon>
            <polyline points="{line_points}" fill="none" stroke="{line_color}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"></polyline>
          </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_value(value: float, value_format: str) -> str:
    if value_format == "percent":
        return f"{value:.2%}"
    if value_format == "currency":
        return f"${value:,.0f}"
    return f"{value:,.4f}"


if __name__ == "__main__":
    main()