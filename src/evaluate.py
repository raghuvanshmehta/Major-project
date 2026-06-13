"""Model evaluation and visualization utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


sns.set_theme(style="whitegrid", palette="deep")


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate regression metrics for price prediction."""
    actual = np.asarray(actual).reshape(-1)
    predicted = np.asarray(predicted).reshape(-1)
    mse = mean_squared_error(actual, predicted)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(actual, predicted)
    non_zero = np.where(actual == 0, np.nan, actual)
    mape = float(np.nanmean(np.abs((actual - predicted) / non_zero)) * 100)
    r2 = r2_score(actual, predicted)
    return {
        "MSE": float(mse),
        "RMSE": rmse,
        "MAE": float(mae),
        "MAPE": mape,
        "R2 Score": float(r2),
    }


def metrics_report(metrics: dict[str, float]) -> str:
    """Return a formatted text report for evaluation metrics."""
    return "\n".join(f"{name}: {value:.4f}" for name, value in metrics.items())


def plot_historical_price(data: pd.DataFrame, ticker: str, save_path: Path | None = None):
    """Plot historical close price."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(data.index, data["Close"], color="#2563eb", linewidth=2)
    ax.set_title(f"{ticker.upper()} Historical Closing Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_training_loss(history, save_path: Path | None = None):
    """Plot training and validation loss curves."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history.history.get("loss", []), label="Training Loss", color="#0f766e")
    ax.plot(history.history.get("val_loss", []), label="Validation Loss", color="#dc2626")
    ax.set_title("ANN Training Loss Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_actual_vs_predicted(
    dates: pd.DatetimeIndex,
    actual: np.ndarray,
    predicted: np.ndarray,
    ticker: str,
    save_path: Path | None = None,
):
    """Plot actual and predicted close prices."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(dates, actual, label="Actual", color="#111827", linewidth=2)
    ax.plot(dates, predicted, label="Predicted", color="#ea580c", linewidth=2)
    ax.set_title(f"{ticker.upper()} Actual vs Predicted Closing Price")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_error_distribution(actual: np.ndarray, predicted: np.ndarray, save_path: Path | None = None):
    """Plot prediction residual distribution."""
    errors = np.asarray(actual).reshape(-1) - np.asarray(predicted).reshape(-1)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(errors, kde=True, ax=ax, color="#7c3aed")
    ax.set_title("Prediction Error Distribution")
    ax.set_xlabel("Actual - Predicted")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_future_forecast(
    historical_data: pd.DataFrame,
    forecast: pd.DataFrame,
    ticker: str,
    save_path: Path | None = None,
):
    """Plot recent historical prices and future forecast."""
    recent = historical_data.tail(120)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(recent.index, recent["Close"], label="Historical Close", color="#2563eb")
    ax.plot(
        forecast["Date"],
        forecast["Predicted Close"],
        marker="o",
        label="Forecast",
        color="#16a34a",
    )
    ax.set_title(f"{ticker.upper()} Future Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig

