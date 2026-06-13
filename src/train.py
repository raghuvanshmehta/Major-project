"""Training pipeline for the ANN stock price predictor."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from .data_loader import fetch_stock_data
from .evaluate import calculate_metrics, metrics_report
from .preprocess import StockPreprocessor
from .utils import MODEL_DIR, ensure_project_dirs, safe_ticker_name, save_json, save_pickle, setup_logging


logger = setup_logging(__name__)


@dataclass
class TrainingResult:
    """Summary of a completed training run."""

    model_path: Path
    scaler_path: Path
    metadata_path: Path
    metrics: dict[str, float]
    history: object
    predictions: pd.DataFrame


def build_ann_model(input_dim: int, learning_rate: float = 0.001) -> Sequential:
    """Build a multi-layer feedforward ANN with backpropagation."""
    model = Sequential(
        [
            Input(shape=(input_dim,)),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(64, activation="relu"),
            Dropout(0.1),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss="mean_squared_error")
    return model


class ANNStockTrainer:
    """End-to-end training pipeline for stock price prediction."""

    def __init__(
        self,
        ticker: str,
        start_date: date | str,
        end_date: date | str,
        window_size: int = 60,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> None:
        self.ticker = ticker.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.window_size = window_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.name = safe_ticker_name(self.ticker)

    def run(self) -> TrainingResult:
        """Download data, train ANN, save model artifacts, and return metrics."""
        ensure_project_dirs()
        data = fetch_stock_data(self.ticker, self.start_date, self.end_date, save=True)

        preprocessor = StockPreprocessor(window_size=self.window_size)
        processed = preprocessor.fit_transform(data)

        model = build_ann_model(input_dim=processed.x_train.shape[1])
        model_path = MODEL_DIR / f"{self.name}_ann_model.keras"
        checkpoint_path = MODEL_DIR / f"{self.name}_best_model.keras"
        log_path = MODEL_DIR / f"{self.name}_training_log.csv"

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True),
            CSVLogger(log_path),
        ]

        logger.info("Training ANN for %s with %s samples", self.ticker, len(processed.x_train))
        history = model.fit(
            processed.x_train,
            processed.y_train,
            validation_split=0.2,
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=1,
        )

        model.save(model_path)
        scaler_path = MODEL_DIR / f"{self.name}_scaler.pkl"
        save_pickle(processed.scaler, scaler_path)

        scaled_predictions = model.predict(processed.x_test, verbose=0)
        actual_prices = StockPreprocessor.inverse_transform_target(
            processed.y_test,
            processed.scaler,
            processed.target_index,
            len(processed.feature_columns),
        )
        predicted_prices = StockPreprocessor.inverse_transform_target(
            scaled_predictions,
            processed.scaler,
            processed.target_index,
            len(processed.feature_columns),
        )

        metrics = calculate_metrics(actual_prices, predicted_prices)
        logger.info("Evaluation for %s:\n%s", self.ticker, metrics_report(metrics))

        predictions = pd.DataFrame(
            {
                "Date": processed.test_dates,
                "Actual Close": actual_prices,
                "Predicted Close": predicted_prices,
            }
        )
        predictions_path = MODEL_DIR / f"{self.name}_test_predictions.csv"
        predictions.to_csv(predictions_path, index=False)

        metadata = {
            "ticker": self.ticker,
            "start_date": str(self.start_date),
            "end_date": str(self.end_date),
            "window_size": self.window_size,
            "feature_columns": processed.feature_columns,
            "target_column": "Close",
            "target_index": processed.target_index,
            "model_path": str(model_path),
            "best_model_path": str(checkpoint_path),
            "scaler_path": str(scaler_path),
            "training_log_path": str(log_path),
            "predictions_path": str(predictions_path),
            "metrics": metrics,
        }
        metadata_path = MODEL_DIR / f"{self.name}_metadata.json"
        save_json(metadata, metadata_path)

        return TrainingResult(
            model_path=model_path,
            scaler_path=scaler_path,
            metadata_path=metadata_path,
            metrics=metrics,
            history=history,
            predictions=predictions,
        )


def train_model(
    ticker: str,
    start_date: date | str,
    end_date: date | str,
    window_size: int = 60,
    epochs: int = 50,
    batch_size: int = 32,
) -> TrainingResult:
    """Function API for training from notebooks, scripts, or Streamlit."""
    trainer = ANNStockTrainer(ticker, start_date, end_date, window_size, epochs, batch_size)
    return trainer.run()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train ANN stock price prediction model.")
    parser.add_argument("--ticker", default="AAPL", help="Stock ticker symbol, e.g. AAPL or RELIANCE.NS")
    parser.add_argument("--start", default="2018-01-01", help="Training start date YYYY-MM-DD")
    parser.add_argument("--end", default=str(date.today()), help="Training end date YYYY-MM-DD")
    parser.add_argument("--window", type=int, default=60, help="Sliding window size")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = train_model(args.ticker, args.start, args.end, args.window, args.epochs, args.batch_size)
    print(metrics_report(result.metrics))
    print(f"Model saved at: {result.model_path}")

