"""Streamlit dashboard for ANN-based stock market price prediction."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:  # pragma: no cover - optional runtime helper
    st_autorefresh = None

from src.data_loader import fetch_stock_data
from src.evaluate import (
    calculate_metrics,
    plot_actual_vs_predicted,
    plot_error_distribution,
    plot_future_forecast,
    plot_historical_price,
)
from src.predict import ANNStockPredictor, load_or_train_error_message
from src.preprocess import StockPreprocessor
from src.train import train_model
from src.utils import MODEL_DIR, load_json, safe_ticker_name


st.set_page_config(
    page_title="Stock Price ANN Predictor",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)


st.markdown(
    """
    <style>
    .main .block-container { padding-top: 1.2rem; max-width: 1180px; }
    div[data-testid="metric-container"] {
        border: 1px solid #e5e7eb;
        padding: 0.75rem;
        border-radius: 8px;
        background: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False, ttl=60)
def cached_fetch(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Fetch stock data with short cache for live dashboard use."""
    return fetch_stock_data(ticker, start, end, save=False)


def metadata_path_for(ticker: str) -> Path:
    """Return expected metadata path for a ticker."""
    return MODEL_DIR / f"{safe_ticker_name(ticker)}_metadata.json"


def show_metrics(metrics: dict[str, float]) -> None:
    """Display metrics in a compact row."""
    cols = st.columns(5)
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.4f}")


def main() -> None:
    """Render the Streamlit dashboard."""
    st.title("Stock Market Price Prediction Using ANN")

    with st.sidebar:
        st.header("Controls")
        ticker = st.text_input("Stock Symbol", value="AAPL").strip().upper()
        today = date.today()
        start_date = st.date_input("Start Date", value=today - timedelta(days=365 * 5))
        end_date = st.date_input("End Date", value=today)
        forecast_days = st.selectbox("Forecast Days", options=[1, 7, 30], index=1)
        window_size = st.slider("Sliding Window", min_value=30, max_value=120, value=60, step=10)
        epochs = st.slider("Training Epochs", min_value=5, max_value=100, value=30, step=5)
        auto_refresh = st.checkbox("Refresh live data every minute", value=False)

        train_clicked = st.button("Train Model", type="primary", use_container_width=True)

    if auto_refresh and st_autorefresh is not None:
        st_autorefresh(interval=60_000, key="live_refresh")
    elif auto_refresh:
        st.info("Install streamlit-autorefresh to enable automatic one-minute refresh.")

    if not ticker:
        st.warning("Enter a stock ticker symbol to continue.")
        return

    if start_date >= end_date:
        st.error("Start date must be earlier than end date.")
        return

    try:
        with st.spinner(f"Fetching {ticker} market data..."):
            data = cached_fetch(ticker, start_date, end_date)
    except Exception as exc:
        st.error(str(exc))
        return

    current_price = float(data["Close"].iloc[-1])
    current_volume = int(data["Volume"].iloc[-1])

    top_cols = st.columns(4)
    top_cols[0].metric("Current Close", f"{current_price:,.2f}")
    top_cols[1].metric("Latest Volume", f"{current_volume:,}")
    top_cols[2].metric("Rows Loaded", f"{len(data):,}")
    top_cols[3].metric("Last Trading Day", data.index[-1].strftime("%Y-%m-%d"))

    if train_clicked:
        try:
            with st.spinner("Training ANN model. This can take a few minutes..."):
                result = train_model(
                    ticker=ticker,
                    start_date=start_date,
                    end_date=end_date,
                    window_size=window_size,
                    epochs=epochs,
                    batch_size=32,
                )
            st.success(f"Model trained and saved: {result.model_path.name}")
            show_metrics(result.metrics)
        except Exception as exc:
            st.error(f"Training failed: {exc}")

    tab_overview, tab_prediction, tab_evaluation, tab_data = st.tabs(
        ["Overview", "Live Prediction", "Evaluation", "Data"]
    )

    with tab_overview:
        st.subheader("Historical Stock Price")
        st.pyplot(plot_historical_price(data, ticker), clear_figure=True)

    with tab_prediction:
        st.subheader("Next Closing Price and Future Forecast")
        try:
            predictor = ANNStockPredictor(ticker)
            predicted_price = predictor.predict_next_close(data)
            forecast = predictor.forecast(data, days=int(forecast_days))

            pred_cols = st.columns(3)
            pred_cols[0].metric("Predicted Next Close", f"{predicted_price:,.2f}")
            pred_cols[1].metric("Difference", f"{predicted_price - current_price:,.2f}")
            pred_cols[2].metric("Forecast Horizon", f"{forecast_days} day(s)")

            st.pyplot(plot_future_forecast(data, forecast, ticker), clear_figure=True)
            st.download_button(
                "Download Forecast CSV",
                forecast.to_csv(index=False).encode("utf-8"),
                file_name=f"{safe_ticker_name(ticker)}_forecast.csv",
                mime="text/csv",
            )
        except FileNotFoundError:
            st.info(load_or_train_error_message(ticker))
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    with tab_evaluation:
        st.subheader("Model Evaluation")
        metadata_path = metadata_path_for(ticker)
        if metadata_path.exists():
            metadata = load_json(metadata_path)
            show_metrics(metadata.get("metrics", {}))
            predictions_path = Path(metadata["predictions_path"])
            if predictions_path.exists():
                predictions = pd.read_csv(predictions_path, parse_dates=["Date"])
                actual = predictions["Actual Close"].to_numpy()
                predicted = predictions["Predicted Close"].to_numpy()
                st.pyplot(
                    plot_actual_vs_predicted(
                        pd.DatetimeIndex(predictions["Date"]),
                        actual,
                        predicted,
                        ticker,
                    ),
                    clear_figure=True,
                )
                st.pyplot(plot_error_distribution(actual, predicted), clear_figure=True)
                st.download_button(
                    "Download Test Predictions CSV",
                    predictions.to_csv(index=False).encode("utf-8"),
                    file_name=f"{safe_ticker_name(ticker)}_test_predictions.csv",
                    mime="text/csv",
                )
        else:
            st.info("Train a model to view evaluation metrics and prediction plots.")

    with tab_data:
        st.subheader("Downloaded OHLCV Data")
        st.dataframe(data.tail(500), use_container_width=True)
        st.download_button(
            "Download Historical Data CSV",
            data.to_csv().encode("utf-8"),
            file_name=f"{safe_ticker_name(ticker)}_historical.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
