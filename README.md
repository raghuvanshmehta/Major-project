# Stock Market Price Prediction Using ANN on Live yfinance Data

This project builds a complete Artificial Neural Network (ANN) system for predicting future stock closing prices using historical and live data from `yfinance`. It is suitable for BCA, B.Tech, MCA, and Data Science final-year academic submissions.

## Features

- Downloads OHLCV data for symbols such as `AAPL`, `MSFT`, `TSLA`, `GOOGL`, `RELIANCE.NS`, and `TCS.NS`
- Cleans missing values and scales features using `MinMaxScaler`
- Creates sliding-window samples, for example previous 60 days to predict the next day close
- Trains a feedforward ANN with Dense hidden layers: 128, 64, and 32 neurons
- Uses Adam optimizer, MSE loss, EarlyStopping, ModelCheckpoint, and CSV training logs
- Evaluates RMSE, MSE, MAE, MAPE, and R2 score
- Provides historical, loss, prediction, error, and forecast plots
- Includes a Streamlit dashboard with live refresh, training, prediction, forecasting, and CSV downloads

## Project Structure

```text
stock-price-ann/
├── data/
├── logs/
├── models/
├── notebooks/
├── screenshots/
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   ├── evaluate.py
│   └── utils.py
├── app.py
├── requirements.txt
├── README.md
└── report/
    ├── INSTALLATION.md
    └── PROJECT_REPORT.md
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## Run the Streamlit Dashboard

```bash
streamlit run app.py
```

Use the sidebar to select a ticker, date range, forecast horizon, and training epochs. Click **Train Model** first for a ticker, then use the Live Prediction and Evaluation tabs.

## Train from Command Line

```bash
python -m src.train --ticker AAPL --start 2018-01-01 --end 2026-06-13 --epochs 50 --window 60
```

The trained model, scaler, metadata, logs, and prediction CSV files are saved in `models/`.

## ANN Algorithm

1. Download historical OHLCV stock data using `yfinance`.
2. Fill missing values using forward and backward fill.
3. Scale all numerical features to the range 0 to 1 using `MinMaxScaler`.
4. Build sliding windows where the previous `N` days are flattened into one ANN input vector.
5. Train a feedforward neural network using Adam and mean squared error.
6. Backpropagation updates weights to reduce prediction error.
7. Convert scaled predictions back to original price units.
8. Evaluate model performance and recursively forecast future closing prices.

## Flowchart

```mermaid
flowchart TD
    A["Start"] --> B["Enter ticker and date range"]
    B --> C["Download OHLCV data from yfinance"]
    C --> D["Clean missing values"]
    D --> E["Scale features using MinMaxScaler"]
    E --> F["Create sliding-window dataset"]
    F --> G["Split train and test data"]
    G --> H["Train feedforward ANN"]
    H --> I["Save model, scaler, and metadata"]
    I --> J["Evaluate metrics and plots"]
    J --> K["Predict next close and future forecast"]
    K --> L["Display Streamlit dashboard"]
```

## System Architecture

```mermaid
flowchart LR
    U["User"] --> S["Streamlit Dashboard"]
    S --> DL["Data Loader: yfinance"]
    DL --> P["Preprocessing Pipeline"]
    P --> M["ANN Training Module"]
    M --> A["Saved Artifacts: model, scaler, metadata"]
    A --> PR["Prediction Module"]
    PR --> S
    M --> E["Evaluation and Visualization"]
    E --> S
```

## Academic Notes

This project uses an ANN feedforward architecture, not LSTM. The previous stock values are flattened into a single vector and passed through Dense layers. The model learns through backpropagation during Keras training.

## Limitations

Stock prices are affected by market sentiment, news, macroeconomic events, and company-specific developments. This model is intended for educational analysis, not financial advice.

