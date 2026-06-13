# Installation Guide

## Prerequisites

- Python 3.10 or newer
- Stable internet connection for `yfinance`
- Recommended RAM: 8 GB or more

## Steps

1. Open a terminal in the project folder.
2. Create a virtual environment.

```bash
python -m venv .venv
```

3. Activate the environment.

```bash
.venv\Scripts\activate
```

4. Install dependencies.

```bash
pip install -r requirements.txt
```

5. Start the dashboard.

```bash
streamlit run app.py
```

6. In the sidebar, enter a symbol such as `AAPL`, select dates, and click **Train Model**.

## Common Issues

- If a ticker returns no data, verify the ticker symbol on Yahoo Finance.
- If TensorFlow installation fails, upgrade `pip` with `python -m pip install --upgrade pip`.
- If training is slow, reduce epochs to 10 or select a shorter date range.

