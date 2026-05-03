# ₿ BTC Next-Hour Predictor — AlphaI × Polaris Challenge

A GBM-based (Geometric Brownian Motion) 95% prediction interval system for BTCUSDT 1-hour bars. Predicts where Bitcoin's price will land one hour from now using Monte Carlo simulation with Student-t distributed innovations to capture fat-tailed return behavior.

## 🎯 Features

- **30-Day Backtest (Part A):** Walk-forward backtest over ~720 hourly bars with no data leakage
- **Live Dashboard (Part B):** Real-time prediction with Plotly chart, deployed on Streamlit Cloud
- **Prediction Persistence (Part C):** Growing timeline of predictions with actual outcomes

## 🧠 Model Details

| Component | Detail |
|-----------|--------|
| **Model** | Geometric Brownian Motion (GBM) |
| **Innovations** | Student-t distribution (fat tails) |
| **Simulations** | 10,000 Monte Carlo paths |
| **Lookback** | 168 bars (7 days), fallback to 336 bars (14 days) |
| **Confidence** | 95% prediction interval |
| **Data Source** | Binance public API (`data-api.binance.vision`) |

### Key Design Decisions

1. **No Peeking:** The backtest strictly uses only data available up to bar N-1 when predicting bar N
2. **Volatility Clustering:** Rolling lookback window naturally adapts to calm vs. volatile regimes
3. **Fat Tails:** Student-t distribution (fitted via MLE) handles Bitcoin's extreme moves better than Gaussian
4. **Adaptive Lookback:** Falls back from 168 to 336 bars if the t-distribution fit yields extreme parameters (df < 2.5)

## 🚀 Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Backtest (Part A)

```bash
python backtest.py
```

This produces:
- `backtest_results.jsonl` — 720 predictions with actuals
- Coverage, average width, and Winkler score printed to console

### Run the Dashboard (Part B + C)

```bash
streamlit run app.py
```

Visit `http://localhost:8501` to see:
- Current BTC price and 95% prediction range
- Plotly chart with last 50 bars + predicted range shaded
- Backtest metrics (if `backtest_results.jsonl` exists)
- Growing prediction history table

## 📁 Project Structure

```
alphaiassign/
├── app.py                    # Streamlit dashboard (Part B + C)
├── gbm_model.py              # GBM + Student-t prediction engine
├── binance_api.py            # Binance data fetching utilities
├── backtest.py               # 30-day backtest runner (Part A)
├── evaluate.py               # Evaluation metrics
├── backtest_results.jsonl    # Generated: backtest predictions
├── predictions_history.json  # Generated: live prediction history
├── requirements.txt          # Python dependencies
├── .streamlit/
│   └── config.toml           # Streamlit theme configuration
└── README.md                 # This file
```

## 📊 Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| **Coverage** | Fraction of actuals inside predicted range | ~0.95 |
| **Average Width** | Mean interval width in dollars | As narrow as possible |
| **Winkler Score** | Combined accuracy + tightness (lower = better) | Minimize |

## 🌐 Deployment

Deployed on **Streamlit Community Cloud**:
1. Push to GitHub
2. Connect repo at [share.streamlit.io](https://share.streamlit.io)
3. Set main file to `app.py`

---

*Built for the AlphaI × Polaris Challenge*
