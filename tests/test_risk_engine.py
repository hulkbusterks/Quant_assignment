from __future__ import annotations

import unittest
from typing import cast

import numpy as np
import pandas as pd

from config import RiskEngineConfig
from data import DataIngestionError, MarketDataFetcher
from main import build_correlation_scenario_summary
from risk import (
    compute_portfolio_returns,
    historical_var,
    monte_carlo_var,
    parametric_var,
    rolling_var_backtest,
)
from scenarios import apply_named_shocks, correlation_spike_var


class RiskEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = RiskEngineConfig()
        self.weights = self.config.weight_array
        self.portfolio_value = self.config.portfolio_value
        self.returns = pd.DataFrame(
            {
                "AAPL": [-0.020, 0.010, -0.015, 0.005, -0.010, 0.012, -0.018, 0.009],
                "GOOGL": [-0.018, 0.008, -0.012, 0.006, -0.011, 0.011, -0.016, 0.007],
                "MSFT": [-0.015, 0.007, -0.010, 0.004, -0.009, 0.010, -0.014, 0.006],
            },
            index=pd.date_range("2024-01-01", periods=8, freq="B"),
        )

    def test_compute_portfolio_returns_matches_weighted_sum(self) -> None:
        portfolio_returns = compute_portfolio_returns(self.returns, self.weights)
        expected = self.returns.mul(self.weights, axis=1).sum(axis=1)
        pd.testing.assert_series_equal(portfolio_returns, expected.rename("portfolio_return"))

    def test_historical_var_uses_loss_quantile(self) -> None:
        portfolio_returns = compute_portfolio_returns(self.returns, self.weights)
        result = historical_var(portfolio_returns, confidence_level=0.95, portfolio_value=self.portfolio_value)

        expected_quantile = float(np.quantile(portfolio_returns, 0.05))
        self.assertAlmostEqual(result.var_return, -expected_quantile)
        self.assertAlmostEqual(result.var_dollar, -expected_quantile * self.portfolio_value)
        self.assertIsNotNone(result.expected_shortfall_return)
        expected_shortfall_return = cast(float, result.expected_shortfall_return)
        self.assertGreaterEqual(expected_shortfall_return, result.var_return)

    def test_parametric_var_returns_expected_shortfall_and_correlation_spike_increases_risk(self) -> None:
        rng = np.random.default_rng(123)
        low_correlation_returns = pd.DataFrame(
            {
                "AAPL": rng.normal(0.0005, 0.0200, size=500),
                "GOOGL": rng.normal(0.0004, 0.0175, size=500),
                "MSFT": rng.normal(0.0003, 0.0150, size=500),
            },
            index=pd.date_range("2022-01-03", periods=500, freq="B"),
        )

        base = parametric_var(low_correlation_returns, self.weights, confidence_level=0.99, portfolio_value=self.portfolio_value)
        stressed = correlation_spike_var(
            low_correlation_returns,
            self.weights,
            confidence_level=0.99,
            portfolio_value=self.portfolio_value,
            forced_correlation=0.85,
        )

        self.assertIsNotNone(base.expected_shortfall_dollar)
        expected_shortfall_dollar = cast(float, base.expected_shortfall_dollar)
        self.assertGreater(expected_shortfall_dollar, base.var_dollar)
        self.assertGreaterEqual(stressed.var_dollar, base.var_dollar)

    def test_correlation_summary_exposes_spike_scenario(self) -> None:
        rng = np.random.default_rng(123)
        low_correlation_returns = pd.DataFrame(
            {
                "AAPL": rng.normal(0.0005, 0.0200, size=500),
                "GOOGL": rng.normal(0.0004, 0.0175, size=500),
                "MSFT": rng.normal(0.0003, 0.0150, size=500),
            },
            index=pd.date_range("2022-01-03", periods=500, freq="B"),
        )

        summary = build_correlation_scenario_summary(low_correlation_returns, self.config)
        self.assertEqual(summary["Confidence"].tolist(), ["95%", "99%"])
        self.assertTrue((summary["Correlation Spike VaR"] >= summary["Base Parametric VaR"]).all())
        self.assertTrue((summary["Forced Correlation"] == self.config.correlation_spike_level).all())

    def test_monte_carlo_var_is_reproducible_with_fixed_seed(self) -> None:
        first = monte_carlo_var(
            self.returns,
            self.weights,
            confidence_level=0.95,
            portfolio_value=self.portfolio_value,
            simulations=5000,
            random_seed=7,
        )
        second = monte_carlo_var(
            self.returns,
            self.weights,
            confidence_level=0.95,
            portfolio_value=self.portfolio_value,
            simulations=5000,
            random_seed=7,
        )

        self.assertAlmostEqual(first.var_return, second.var_return)
        self.assertAlmostEqual(first.var_dollar, second.var_dollar)
        self.assertIsNotNone(first.expected_shortfall_return)
        self.assertIsNotNone(second.expected_shortfall_return)
        first_expected_shortfall = cast(float, first.expected_shortfall_return)
        second_expected_shortfall = cast(float, second.expected_shortfall_return)
        self.assertAlmostEqual(first_expected_shortfall, second_expected_shortfall)
        self.assertGreaterEqual(first_expected_shortfall, first.var_return)

    def test_apply_named_shocks_returns_expected_portfolio_impacts(self) -> None:
        scenarios = apply_named_shocks(self.weights, self.portfolio_value, ["AAPL", "GOOGL", "MSFT"])
        by_name = {scenario.name: scenario for scenario in scenarios}

        self.assertAlmostEqual(by_name["2008 Shock"].shocked_return, -0.0715)
        self.assertAlmostEqual(by_name["2008 Shock"].dollar_impact, -71_500.0)
        self.assertAlmostEqual(by_name["Tech Drawdown"].shocked_return, -0.10)
        self.assertAlmostEqual(by_name["Tech Drawdown"].dollar_impact, -100_000.0)

    def test_rolling_backtest_counts_observations_and_breaches(self) -> None:
        repeated_returns = pd.concat([self.returns] * 40, ignore_index=True)
        repeated_returns.index = pd.date_range("2023-01-02", periods=len(repeated_returns), freq="B")

        result = rolling_var_backtest(
            repeated_returns,
            self.weights,
            portfolio_value=self.portfolio_value,
            confidence_level=0.95,
            window=20,
            method="historical",
        )

        self.assertEqual(result.observations, len(repeated_returns) - 20)
        self.assertGreaterEqual(result.breaches, 0)
        self.assertLessEqual(result.breaches, result.observations)
        self.assertAlmostEqual(result.expected_breach_rate, 0.05)

    def test_clean_prices_forward_fills_small_gaps(self) -> None:
        dates = pd.date_range("2024-01-01", periods=40, freq="B")
        prices = pd.DataFrame(
            {
                "AAPL": np.linspace(100.0, 120.0, num=40),
                "GOOGL": np.linspace(200.0, 230.0, num=40),
                "MSFT": np.linspace(300.0, 320.0, num=40),
            },
            index=dates,
        )
        prices.iloc[1, 0] = np.nan

        cleaned = MarketDataFetcher._clean_prices(prices)
        self.assertFalse(cleaned.isna().any().any())
        self.assertEqual(cleaned.iloc[1, 0], 100.0)

    def test_clean_prices_rejects_excessive_missing_data(self) -> None:
        prices = pd.DataFrame(
            {
                "AAPL": [100.0, np.nan, np.nan, np.nan],
                "GOOGL": [200.0, 201.0, 202.0, 203.0],
                "MSFT": [300.0, 301.0, 302.0, 303.0],
            },
            index=pd.date_range("2024-01-01", periods=4, freq="B"),
        )

        with self.assertRaises(DataIngestionError):
            MarketDataFetcher._clean_prices(prices)


if __name__ == "__main__":
    unittest.main()