"""Preprocessing helpers for ANN stock prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
TARGET_COLUMN = "Close"


@dataclass
class PreprocessedData:
    """Container for transformed model-ready arrays."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
    scaler: MinMaxScaler
    scaled_data: np.ndarray
    cleaned_data: pd.DataFrame
    feature_columns: list[str]
    target_index: int


class StockPreprocessor:
    """Clean, scale, and transform stock data into sliding-window samples."""

    def __init__(
        self,
        window_size: int = 60,
        feature_columns: Iterable[str] = FEATURE_COLUMNS,
        target_column: str = TARGET_COLUMN,
    ) -> None:
        self.window_size = window_size
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def clean_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values and enforce numeric feature columns."""
        if data.empty:
            raise ValueError("Input data is empty.")

        cleaned = data.copy()
        cleaned = cleaned.loc[:, self.feature_columns]
        cleaned = cleaned.apply(pd.to_numeric, errors="coerce")
        cleaned = cleaned.ffill().bfill().dropna()

        if len(cleaned) <= self.window_size:
            raise ValueError(
                f"Need more than {self.window_size} rows after cleaning; got {len(cleaned)}."
            )
        return cleaned

    def fit_transform(self, data: pd.DataFrame) -> PreprocessedData:
        """Return train/test arrays and fitted scaler for ANN training."""
        cleaned = self.clean_data(data)
        scaled = self.scaler.fit_transform(cleaned)
        x, y, target_dates = self.create_windows(scaled, cleaned.index)
        x = x.reshape(x.shape[0], -1)

        split_index = int(len(x) * 0.8)
        if split_index == 0 or split_index == len(x):
            raise ValueError("Not enough samples to create a train/test split.")

        x_train, x_test = x[:split_index], x[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]
        train_dates = target_dates[:split_index]
        test_dates = target_dates[split_index:]

        return PreprocessedData(
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            train_dates=train_dates,
            test_dates=test_dates,
            scaler=self.scaler,
            scaled_data=scaled,
            cleaned_data=cleaned,
            feature_columns=self.feature_columns,
            target_index=self.feature_columns.index(self.target_column),
        )

    def create_windows(
        self, scaled_data: np.ndarray, dates: pd.DatetimeIndex
    ) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        """Create previous-N-day windows to predict the next closing price."""
        target_index = self.feature_columns.index(self.target_column)
        x_values: list[np.ndarray] = []
        y_values: list[float] = []
        target_dates: list[pd.Timestamp] = []

        for row_index in range(self.window_size, len(scaled_data)):
            x_values.append(scaled_data[row_index - self.window_size : row_index])
            y_values.append(float(scaled_data[row_index, target_index]))
            target_dates.append(dates[row_index])

        return (
            np.array(x_values, dtype=np.float32),
            np.array(y_values, dtype=np.float32),
            pd.DatetimeIndex(target_dates),
        )

    @staticmethod
    def inverse_transform_target(
        scaled_values: np.ndarray,
        scaler: MinMaxScaler,
        target_index: int,
        feature_count: int,
    ) -> np.ndarray:
        """Convert scaled close-price predictions back to original currency units."""
        values = np.asarray(scaled_values).reshape(-1)
        placeholder = np.zeros((len(values), feature_count))
        placeholder[:, target_index] = values
        return scaler.inverse_transform(placeholder)[:, target_index]


def chronological_train_test_split(
    x: np.ndarray, y: np.ndarray, test_size: float = 0.2
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Optional chronological split helper kept separate from sklearn's shuffled default."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    split_index = int(len(x) * (1 - test_size))
    return x[:split_index], x[split_index:], y[:split_index], y[split_index:]


def shuffled_train_test_split(
    x: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expose sklearn train_test_split for experiments where shuffling is desired."""
    return train_test_split(x, y, test_size=test_size, random_state=random_state, shuffle=True)

