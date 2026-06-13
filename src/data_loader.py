"""Data collection utilities using yfinance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yfinance as yf

from .utils import DATA_DIR, safe_ticker_name, setup_logging


logger = setup_logging(__name__)


@dataclass(frozen=True)
class StockDataLoader:
    """Fetch and store historical stock market data from Yahoo Finance."""

    ticker: str
    start_date: date | str
    end_date: date | str
    interval: str = "1d"

    required_columns = ("Open", "High", "Low", "Close", "Adj Close", "Volume")

    def fetch(self) -> pd.DataFrame:
        """Download stock OHLCV data for the configured ticker and date range."""
        logger.info("Downloading %s from %s to %s", self.ticker, self.start_date, self.end_date)
        try:
            data = yf.download(
                tickers=self.ticker,
                start=str(self.start_date),
                end=str(self.end_date),
                interval=self.interval,
                auto_adjust=False,
                progress=False,
                threads=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to download data for {self.ticker}: {exc}") from exc

        if data.empty:
            raise ValueError(
                f"No data returned for ticker '{self.ticker}'. Check the symbol and date range."
            )

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        missing_columns = [column for column in self.required_columns if column not in data.columns]
        if missing_columns:
            raise ValueError(f"Downloaded data is missing columns: {missing_columns}")

        data = data.loc[:, list(self.required_columns)].copy()
        data.index = pd.to_datetime(data.index)
        data = data.sort_index()
        return data

    def save_csv(self, data: pd.DataFrame, directory: Path = DATA_DIR) -> Path:
        """Save downloaded data to the data directory."""
        directory.mkdir(parents=True, exist_ok=True)
        output_path = directory / f"{safe_ticker_name(self.ticker)}_historical.csv"
        data.to_csv(output_path)
        logger.info("Saved raw data to %s", output_path)
        return output_path


def fetch_stock_data(
    ticker: str,
    start_date: date | str,
    end_date: date | str,
    interval: str = "1d",
    save: bool = False,
) -> pd.DataFrame:
    """Convenience function for downloading stock data."""
    loader = StockDataLoader(ticker=ticker, start_date=start_date, end_date=end_date, interval=interval)
    data = loader.fetch()
    if save:
        loader.save_csv(data)
    return data

