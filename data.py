from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterable, cast

import numpy as np
import pandas as pd
import yfinance as yf


class DataIngestionError(Exception):
    """Raised when market data cannot be downloaded or cleaned."""


@dataclass(frozen=True)
class MarketDataFetcher:
    tickers: list[str]
    lookback_years: int = 5

    def fetch_log_returns(self) -> pd.DataFrame:
        if not self.tickers:
            raise DataIngestionError("At least one ticker is required.")

        end_date = date.today()
        start_date = end_date - timedelta(days=365 * self.lookback_years)

        raw_data = yf.download(
            tickers=self.tickers,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            auto_adjust=False,
            progress=False,
            threads=False,
        )

        if raw_data.empty:
            raise DataIngestionError("No data returned from yfinance.")

        prices = self._extract_adjusted_close(raw_data, self.tickers)
        cleaned_prices = self._clean_prices(prices)

        log_returns = np.log(cleaned_prices / cleaned_prices.shift(1)).dropna(how="any")
        if log_returns.empty:
            raise DataIngestionError("Insufficient data after computing log returns.")

        return log_returns

    @staticmethod
    def _extract_adjusted_close(raw_data: pd.DataFrame, tickers: Iterable[str]) -> pd.DataFrame:
        requested_tickers = list(tickers)

        if isinstance(raw_data.columns, pd.MultiIndex):
            price_field = "Adj Close" if "Adj Close" in raw_data.columns.get_level_values(0) else "Close"
            prices = cast(pd.DataFrame, raw_data.xs(price_field, axis=1, level=0, drop_level=True)).copy()
        else:
            if "Adj Close" in raw_data.columns:
                prices = cast(pd.DataFrame, raw_data[["Adj Close"]].copy())
            elif "Close" in raw_data.columns:
                prices = cast(pd.DataFrame, raw_data[["Close"]].copy())
            else:
                raise DataIngestionError("Adjusted close prices were not present in the download.")

            if len(requested_tickers) != 1:
                raise DataIngestionError("Unexpected single-level columns for multiple tickers.")

            prices.columns = requested_tickers

        missing_tickers = [ticker for ticker in requested_tickers if ticker not in prices.columns]
        if missing_tickers:
            raise DataIngestionError(f"Missing tickers in downloaded data: {missing_tickers}")

        selected_prices = cast(pd.DataFrame, prices.loc[:, requested_tickers])
        return cast(pd.DataFrame, selected_prices.astype(float))

    @staticmethod
    def _clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
        sorted_prices = cast(pd.DataFrame, prices.sort_index())
        deduplicated_mask = ~prices.index.duplicated(keep="last")
        deduplicated_prices = cast(pd.DataFrame, sorted_prices.loc[deduplicated_mask, :])
        cleaned = cast(pd.DataFrame, deduplicated_prices.copy())

        missing_ratio = cleaned.isna().mean()
        problematic_tickers = missing_ratio[missing_ratio > 0.05].index.tolist()
        if problematic_tickers:
            raise DataIngestionError(
                f"Excessive missing data detected for tickers: {problematic_tickers}"
            )

        cleaned = cleaned.ffill().dropna(how="any")
        if cleaned.empty:
            raise DataIngestionError("No clean price history available after gap handling.")

        return cleaned