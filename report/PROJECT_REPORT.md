# Project Report

## Title

Stock Market Price Prediction Using Artificial Neural Network (ANN) on Live Data from yfinance

## Abstract

The project develops an end-to-end stock market price prediction system using a Multi-Layer Feedforward Artificial Neural Network. Historical and recent stock data are collected through the `yfinance` API, preprocessed using missing-value handling and MinMax normalization, and converted into sliding-window input samples. The trained ANN predicts the next closing price and supports recursive forecasting for 1, 7, and 30 days. A Streamlit dashboard provides data collection, model training, evaluation metrics, visualization, live prediction, and CSV download features.

## Problem Statement

Stock price movement is complex and nonlinear because it depends on historical price action, trading volume, market trends, and external events. Manual analysis can be time-consuming and inconsistent. The objective of this project is to design and implement a machine learning system that learns patterns from historical OHLCV data and predicts future closing prices using an ANN.

## Objectives

- Collect historical and live stock market data from `yfinance`
- Preprocess data using cleaning, scaling, and sliding-window creation
- Train a feedforward ANN with backpropagation
- Evaluate prediction accuracy using standard regression metrics
- Visualize historical trends, predictions, errors, and forecasts
- Deploy the workflow through a Streamlit dashboard

## Methodology

The system downloads stock data containing Open, High, Low, Close, Adjusted Close, and Volume. Missing values are handled through forward fill and backward fill. Each numerical feature is scaled between 0 and 1 using `MinMaxScaler`. A sliding window of 60 previous trading days is used as the ANN input, and the next day closing price is used as the output target.

The ANN has three hidden Dense layers with ReLU activation. The model is compiled with Adam optimizer and Mean Squared Error loss. During training, Keras uses backpropagation to calculate gradients and update weights. EarlyStopping prevents overfitting, while ModelCheckpoint stores the best model.

## Algorithm

1. Input ticker symbol and date range.
2. Download OHLCV data from Yahoo Finance using `yfinance`.
3. Clean the dataset and fill missing values.
4. Scale all feature values using `MinMaxScaler`.
5. Create sliding windows: previous 60 days as input and next close as target.
6. Split data chronologically into training and testing sets.
7. Build ANN with Dense(128), Dense(64), Dense(32), and Dense(1).
8. Train the ANN using Adam, MSE, and backpropagation.
9. Save trained model, scaler, metadata, and logs.
10. Evaluate predictions using RMSE, MSE, MAE, MAPE, and R2.
11. Forecast future prices recursively.
12. Display results on Streamlit dashboard.

## Flowchart

```mermaid
flowchart TD
    A["Start"] --> B["User enters ticker and date range"]
    B --> C["Fetch data using yfinance"]
    C --> D["Handle missing values"]
    D --> E["Apply MinMaxScaler"]
    E --> F["Create sliding-window samples"]
    F --> G["Train/Test split"]
    G --> H["Build ANN model"]
    H --> I["Train with backpropagation"]
    I --> J["Evaluate model"]
    J --> K["Generate future forecast"]
    K --> L["Show dashboard and CSV downloads"]
    L --> M["End"]
```

## System Architecture Diagram

```mermaid
flowchart LR
    A["Streamlit UI"] --> B["Data Loader"]
    B --> C["Preprocessing"]
    C --> D["ANN Training"]
    D --> E["Model Storage"]
    E --> F["Prediction Engine"]
    F --> A
    D --> G["Evaluation Module"]
    G --> H["Visualization Module"]
    H --> A
```

## Model Architecture

| Layer | Neurons | Activation |
| --- | ---: | --- |
| Input | window_size * 6 | None |
| Dense 1 | 128 | ReLU |
| Dense 2 | 64 | ReLU |
| Dense 3 | 32 | ReLU |
| Output | 1 | Linear |

## Evaluation Metrics

- MSE: Mean Squared Error
- RMSE: Root Mean Squared Error
- MAE: Mean Absolute Error
- MAPE: Mean Absolute Percentage Error
- R2 Score: Goodness of fit

## Results Section

After training the model from the dashboard or command line, fill in the following table.

| Stock | Date Range | Window | Epochs | RMSE | MAE | MAPE | R2 Score |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AAPL | 2018-01-01 to 2026-06-13 | 60 | 50 | To be generated | To be generated | To be generated | To be generated |

## Sample Output Screenshots

Place screenshots in the `screenshots/` folder after running the Streamlit app.

- `screenshots/dashboard_overview.png`
- `screenshots/live_prediction.png`
- `screenshots/evaluation_metrics.png`

## Future Scope

- Include news sentiment analysis from financial headlines
- Compare ANN performance with LSTM, GRU, Random Forest, and XGBoost
- Add technical indicators such as RSI, MACD, Bollinger Bands, and moving averages
- Deploy the dashboard on Streamlit Community Cloud
- Add portfolio-level predictions for multiple stocks
- Integrate real-time alerts and email notifications

## Conclusion

The project demonstrates how an ANN can be used to learn nonlinear relationships from historical stock data and estimate future closing prices. The complete pipeline covers data acquisition, preprocessing, model training, evaluation, visualization, and deployment through a modern dashboard.

