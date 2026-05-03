"""
AlphaI × Polaris — BTC Next-Hour Predictor Dashboard

Live Streamlit dashboard that:
- Fetches the latest BTCUSDT 1h data from Binance
- Runs GBM + Student-t model to predict the next hour's 95% range
- Displays current price, prediction interval, and backtest metrics
- Shows a Plotly chart with price history and predicted range
- Persists predictions for a growing timeline (Part C)
"""

import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from binance_api import fetch_klines
from gbm_model import predict_interval
from evaluate import evaluate, load_predictions_from_jsonl

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BTC Next-Hour Predictor | AlphaI Challenge",
    page_icon="₿",
    layout="wide",
)

# ─── Constants ───────────────────────────────────────────────────────────────

PREDICTIONS_FILE = "predictions_history.json"
BACKTEST_FILE = "backtest_results.jsonl"
N_CHART_BARS = 50
N_FETCH_BARS = 500
LOOKBACK = 168
FALLBACK_LOOKBACK = 336


# ─── Helper Functions ────────────────────────────────────────────────────────

def load_prediction_history() -> list[dict]:
    """Load saved prediction history from JSON file."""
    if os.path.exists(PREDICTIONS_FILE):
        try:
            with open(PREDICTIONS_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []


def save_prediction_history(history: list[dict]):
    """Save prediction history to JSON file."""
    with open(PREDICTIONS_FILE, "w") as f:
        json.dump(history, f, indent=2, default=str)


def get_backtest_metrics() -> dict | None:
    """Load backtest metrics from the JSONL file if it exists."""
    if not os.path.exists(BACKTEST_FILE):
        return None
    try:
        predictions = load_predictions_from_jsonl(BACKTEST_FILE)
        if predictions:
            return evaluate(predictions)
    except Exception:
        return None
    return None


def update_history_with_actuals(history: list[dict], df: pd.DataFrame):
    """Fill in actual prices for past predictions whose bar has now closed."""
    close_times = {
        str(row["open_time"]): row["close"]
        for _, row in df.iterrows()
    }
    for entry in history:
        if entry.get("actual") is None:
            pred_target = entry.get("target_time", "")
            # Try to match with actual bar data
            for ts_key, close_val in close_times.items():
                if pred_target and pred_target[:13] == ts_key[:13]:  # Match to the hour
                    entry["actual"] = close_val
                    entry["hit"] = entry["lower"] <= close_val <= entry["upper"]
                    break


def format_currency(value: float) -> str:
    """Format a number as USD currency."""
    return f"${value:,.2f}"


# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Global font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Hero prediction box */
    .prediction-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border: 1px solid rgba(255, 165, 0, 0.3);
        border-radius: 16px;
        padding: 28px 32px;
        text-align: center;
        margin: 12px 0 24px 0;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
    }
    .prediction-box h2 {
        color: #ffa500;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 8px;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .prediction-box .range {
        color: #ffffff;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: 0.5px;
    }
    .prediction-box .separator {
        color: #ffa500;
        margin: 0 10px;
    }
    .prediction-box .meta {
        color: #8892b0;
        font-size: 0.85rem;
        margin-top: 8px;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e1e30, #252540);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.2);
    }
    div[data-testid="stMetric"] label {
        color: #8892b0 !important;
        font-weight: 600;
        text-transform: uppercase;
        font-size: 0.75rem;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #e6f1ff !important;
        font-weight: 700;
    }

    /* Table styling */
    .stDataFrame { border-radius: 8px; overflow: hidden; }

    /* Header */
    .main-header {
        text-align: center;
        padding: 10px 0 0 0;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #ffa500, #ff6b35);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .main-header p {
        color: #8892b0;
        font-size: 0.95rem;
        margin-top: 4px;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ─── Header ──────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>₿ BTC Next-Hour Predictor</h1>
    <p>GBM + Student-t Monte Carlo · AlphaI × Polaris Challenge</p>
</div>
""", unsafe_allow_html=True)

# ─── Fetch Live Data ─────────────────────────────────────────────────────────

with st.spinner("Fetching latest BTCUSDT data from Binance..."):
    try:
        df = fetch_klines(symbol="BTCUSDT", interval="1h", limit=N_FETCH_BARS)
        if df.empty:
            st.error("Failed to fetch data from Binance. Please try again.")
            st.stop()
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        st.stop()

close_prices = df["close"].values
current_price = close_prices[-1]
latest_time = df["open_time"].iloc[-1]

# ─── Run Prediction ──────────────────────────────────────────────────────────

try:
    prediction = predict_interval(
        close_prices=close_prices,
        confidence=0.95,
        n_simulations=10_000,
        lookback=LOOKBACK,
        fallback_lookback=FALLBACK_LOOKBACK,
    )
except Exception as e:
    st.error(f"Prediction error: {e}")
    st.stop()

# ─── Load Backtest Metrics ───────────────────────────────────────────────────

backtest_metrics = get_backtest_metrics()

# ─── KPI Row ─────────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("BTC Price", format_currency(current_price))
with col2:
    if backtest_metrics:
        cov = backtest_metrics["coverage_95"]
        st.metric("Coverage (95%)", f"{cov:.4f}", delta=f"{(cov - 0.95):.4f}")
    else:
        st.metric("Coverage (95%)", "Run backtest")
with col3:
    if backtest_metrics:
        st.metric("Avg Width", format_currency(backtest_metrics["avg_width"]))
    else:
        st.metric("Avg Width", "—")
with col4:
    if backtest_metrics:
        st.metric("Winkler Score", f"{backtest_metrics['mean_winkler_95']:,.2f}")
    else:
        st.metric("Winkler Score", "—")

# ─── Prediction Box ──────────────────────────────────────────────────────────

pred_width = prediction["upper"] - prediction["lower"]
st.markdown(f"""
<div class="prediction-box">
    <h2>🔮 Predicted 95% Range — Next Hour</h2>
    <div class="range">
        {format_currency(prediction['lower'])}
        <span class="separator">—</span>
        {format_currency(prediction['upper'])}
    </div>
    <div class="meta">
        Width: {format_currency(pred_width)} · 
        Volatility: {prediction['volatility']:.6f} · 
        Student-t df: {prediction['df']:.1f} · 
        Lookback: {prediction['lookback_used']} bars
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Chart ───────────────────────────────────────────────────────────────────

st.subheader("📈 Price Chart — Last 50 Bars")

chart_df = df.tail(N_CHART_BARS).copy()

fig = go.Figure()

# Candlestick-style close price line
fig.add_trace(go.Scatter(
    x=chart_df["open_time"],
    y=chart_df["close"],
    mode="lines+markers",
    name="Close Price",
    line=dict(color="#ffa500", width=2.5),
    marker=dict(size=3, color="#ffa500"),
    hovertemplate="<b>%{x|%b %d, %H:%M}</b><br>Close: $%{y:,.2f}<extra></extra>",
))

# Predicted range for next bar — extend one hour beyond last bar
next_bar_time = chart_df["open_time"].iloc[-1] + pd.Timedelta(hours=1)

# Shaded prediction region
fig.add_trace(go.Scatter(
    x=[chart_df["open_time"].iloc[-1], next_bar_time, next_bar_time, chart_df["open_time"].iloc[-1]],
    y=[prediction["lower"], prediction["lower"], prediction["upper"], prediction["upper"]],
    fill="toself",
    fillcolor="rgba(255, 165, 0, 0.15)",
    line=dict(color="rgba(255, 165, 0, 0.5)", width=1),
    name="95% Predicted Range",
    hovertemplate=(
        "<b>Prediction</b><br>"
        f"Lower: {format_currency(prediction['lower'])}<br>"
        f"Upper: {format_currency(prediction['upper'])}"
        "<extra></extra>"
    ),
))

# Prediction midpoint marker
mid = (prediction["lower"] + prediction["upper"]) / 2
fig.add_trace(go.Scatter(
    x=[next_bar_time],
    y=[mid],
    mode="markers",
    marker=dict(size=10, color="#ff6b35", symbol="diamond"),
    name="Predicted Midpoint",
    showlegend=False,
    hovertemplate=f"Midpoint: {format_currency(mid)}<extra></extra>",
))

fig.update_layout(
    template="plotly_dark",
    height=480,
    margin=dict(l=20, r=20, t=40, b=20),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,15,30,0.8)",
    xaxis=dict(
        title="",
        gridcolor="rgba(255,255,255,0.05)",
        showgrid=True,
    ),
    yaxis=dict(
        title="Price (USDT)",
        gridcolor="rgba(255,255,255,0.05)",
        showgrid=True,
        tickformat="$,.0f",
    ),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
    ),
    hovermode="x unified",
)

st.plotly_chart(fig, width="stretch")

# ─── Persistence (Part C) ───────────────────────────────────────────────────

# Save current prediction
history = load_prediction_history()
update_history_with_actuals(history, df)

# Add new prediction (avoid duplicates based on target_time)
target_time_str = str(next_bar_time)
already_saved = any(
    entry.get("target_time", "")[:13] == target_time_str[:13]
    for entry in history
)

if not already_saved:
    new_entry = {
        "predicted_at": datetime.now(timezone.utc).isoformat(),
        "target_time": target_time_str,
        "current_price": float(current_price),
        "lower": float(prediction["lower"]),
        "upper": float(prediction["upper"]),
        "volatility": float(prediction["volatility"]),
        "df": float(prediction["df"]),
        "lookback_used": int(prediction["lookback_used"]),
        "actual": None,
        "hit": None,
    }
    history.append(new_entry)

save_prediction_history(history)

# Display history
if history:
    st.subheader("📜 Prediction History")

    hist_df = pd.DataFrame(history)

    # Format for display
    display_cols = ["predicted_at", "target_time", "current_price", "lower", "upper", "actual", "hit"]
    available_cols = [c for c in display_cols if c in hist_df.columns]
    display_df = hist_df[available_cols].copy()

    # Rename for readability
    col_rename = {
        "predicted_at": "Predicted At",
        "target_time": "Target Hour",
        "current_price": "Price at Prediction",
        "lower": "Lower Bound",
        "upper": "Upper Bound",
        "actual": "Actual Price",
        "hit": "Hit?",
    }
    display_df = display_df.rename(columns=col_rename)

    # Show most recent first
    display_df = display_df.iloc[::-1].reset_index(drop=True)

    st.dataframe(
        display_df,
        width="stretch",
        hide_index=True,
    )

    # History stats
    resolved = [e for e in history if e.get("actual") is not None]
    if resolved:
        hist_coverage = sum(1 for e in resolved if e.get("hit")) / len(resolved)
        st.caption(
            f"📊 History: {len(resolved)} resolved predictions · "
            f"Coverage: {hist_coverage:.1%} · "
            f"Total tracked: {len(history)}"
        )

# ─── Footer ──────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    f"Last updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} · "
    f"Data: Binance BTCUSDT 1h · "
    f"Model: GBM + Student-t (df={prediction['df']:.1f}) · "
    f"Simulations: 10,000"
)
