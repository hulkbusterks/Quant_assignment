from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RiskEngineConfig:
    tickers: tuple[str, ...] = ("AAPL", "GOOGL", "MSFT")
    weights: tuple[float, ...] = (0.40, 0.35, 0.25)
    portfolio_value: float = 1_000_000.0
    confidence_levels: tuple[float, ...] = (0.95, 0.99)
    lookback_years: int = 5
    monte_carlo_simulations: int = 10_000
    backtest_window: int = 250
    correlation_spike_level: float = 0.85

    def __post_init__(self) -> None:
        if len(self.tickers) != len(self.weights):
            raise ValueError("Tickers and weights must have the same length.")
        if not np.isclose(sum(self.weights), 1.0):
            raise ValueError("Portfolio weights must sum to 1.0.")
        if self.portfolio_value <= 0:
            raise ValueError("Portfolio value must be positive.")

    @property
    def weight_array(self) -> np.ndarray:
        return np.asarray(self.weights, dtype=float)


DEFAULT_CONFIG = RiskEngineConfig()