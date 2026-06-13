"""Prediction utilities for trained ANN models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from .data_loader import fetch_stock_data
from .preprocess import FEATURE_COLUMNS, StockPreprocessor
from .utils import MODEL_DIR, load_json, load_pickle, safe_ticker_name, setup_logging


logger = setup_logging(__name__)


@dataclass
class PredictionArtifacts:
    """Loaded model artifacts required for inference."""

    model: object
    scaler: object
    metadata: dict


class ANNStockPredictor:
    """Load a saved ANN model and make next-day or multi-day forecasts."""

    def __init__(self, ticker: str, model_dir: Path = MODEL_DIR) -> None:
        self.ticker = ticker.upper()
        self.name = safe_ticker_name(self.ticker)
        self.model_dir = model_dir
        self.artifacts = self._load_artifacts()

    def _load_artifacts(self) -> PredictionArtifacts:
        metadata_path = self.model_dir / f"{self.name}_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"No trained model metadata found for {self.ticker}. Train the model first."
            )
        metadata = load_json(metadata_path)
        model = load_model(metadata["model_path"])
        scaler = load_pickle(Path(metadata["scaler_path"]))
        return PredictionArtifacts(model=model, scaler=scaler, metadata=metadata)

    def predict_next_close(self, recent_data: pd.DataFrame) -> float:
        """Predict the next closing price from recent stock data."""
        window_size = int(self.artifacts.metadata["window_size"])
        feature_columns = self.artifacts.metadata["feature_columns"]
        target_index = int(self.artifacts.metadata["target_index"])

        cleaned = recent_data.loc[:, feature_columns].apply(pd.to_numeric, errors="coerce").ffill().bfill()
        if len(cleaned) < window_size:
            raise ValueError(f"At least {window_size} rows are required for prediction.")

        scaled = self.artifacts.scaler.transform(cleaned.tail(window_size))
        model_input = scaled.reshape(1, -1)
        scaled_prediction = self.artifacts.model.predict(model_input, verbose=0)
        prediction = StockPreprocessor.inverse_transform_target(
            scaled_prediction,
            self.artifacts.scaler,
            target_index,
            len(feature_columns),
        )
        return float(prediction[0])

    def forecast(self, recent_data: pd.DataFrame, days: int = 7) -> pd.DataFrame:
        """Forecast future closing prices using recursive prediction."""
        if days < 1:
            raise ValueError("Forecast days must be at least 1.")

        window_size = int(self.artifacts.metadata["window_size"])
        feature_columns = self.artifacts.metadata["feature_columns"]
        target_index = int(self.artifacts.metadata["target_index"])

        working = recent_data.loc[:, feature_columns].copy()
        working = working.apply(pd.to_numeric, errors="coerce").ffill().bfill()
        if len(working) < window_size:
            raise ValueError(f"At least {window_size} rows are required for forecasting.")

        future_rows: list[dict[str, float | pd.Timestamp]] = []
        last_date = pd.to_datetime(working.index[-1])

        for step in range(1, days + 1):
            scaled_window = self.artifacts.scaler.transform(working.tail(window_size))
            scaled_prediction = self.artifacts.model.predict(scaled_window.reshape(1, -1), verbose=0)
            predicted_close = StockPreprocessor.inverse_transform_target(
                scaled_prediction,
                self.artifacts.scaler,
                target_index,
                len(feature_columns),
            )[0]

            last_known = working.iloc[-1].copy()
            next_row = last_known.copy()
            for price_column in ("Open", "High", "Low", "Close", "Adj Close"):
                if price_column in next_row:
                    next_row[price_column] = predicted_close
            if "Volume" in next_row:
                next_row["Volume"] = working["Volume"].tail(20).mean()

            next_date = pd.bdate_range(last_date, periods=step + 1)[-1]
            working.loc[next_date] = next_row
            future_rows.append({"Date": next_date, "Predicted Close": float(predicted_close)})

        return pd.DataFrame(future_rows)


def load_or_train_error_message(ticker: str) -> str:
    """Return a helpful message when prediction artifacts are missing."""
    return (
        f"Model files for {ticker.upper()} were not found. "
        "Use the dashboard Train Model button or run src/train.py first."
    )


def live_prediction(
    ticker: str,
    start_date: date | str,
    end_date: date | str,
    days: int = 1,
) -> tuple[float, pd.DataFrame]:
    """Fetch latest data and return next close plus recursive forecast."""
    data = fetch_stock_data(ticker, start_date, end_date)
    predictor = ANNStockPredictor(ticker)
    next_close = predictor.predict_next_close(data)
    forecast = predictor.forecast(data, days=days)
    return next_close, forecast

