"""
AlphaI × Polaris — BTC Next-Hour Predictor Dashboard
Premium QuantTerminal UI with live predictions and backtest metrics.
"""

import json
import os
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
    page_title="AlphaI QuantTerminal | BTC Forecast",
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

# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_prediction_history() -> list[dict]:
    if os.path.exists(PREDICTIONS_FILE):
        try:
            with open(PREDICTIONS_FILE, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []

def save_prediction_history(history: list[dict]):
    with open(PREDICTIONS_FILE, "w") as f:
        json.dump(history, f, indent=2, default=str)

def get_backtest_metrics() -> dict | None:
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
    close_times = {
        str(row["open_time"]): row["close"]
        for _, row in df.iterrows()
    }
    for entry in history:
        if entry.get("actual") is None:
            pred_target = entry.get("target_time", "")
            for ts_key, close_val in close_times.items():
                if pred_target and pred_target[:13] == ts_key[:13]:
                    entry["actual"] = close_val
                    entry["hit"] = entry["lower"] <= close_val <= entry["upper"]
                    break

def fmt(value: float) -> str:
    return f"${value:,.2f}"

# ─── CSS: Trading Terminal Theme ─────────────────────────────────────────────

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=swap');

    /* Root overrides */
    .stApp { background-color: #0B0E11 !important; }
    section[data-testid="stSidebar"] { display: none !important; }
    header[data-testid="stHeader"] { display: none !important; }
    .block-container { padding-top: 0 !important; max-width: 100% !important; padding-left: 1rem !important; padding-right: 1rem !important; }
    div[data-testid="stMetric"] { background: transparent !important; border: none !important; padding: 0 !important; box-shadow: none !important; }
    div[data-testid="stMetric"] label { display: none !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { display: none !important; }
    footer { display: none !important; }
    #MainMenu { display: none !important; }

    html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; color: #dde3e7; }

    /* Custom components */
    .top-bar {
        background: #0B0E11; border-bottom: 1px solid #2B3139;
        display: flex; justify-content: space-between; align-items: center;
        padding: 0 20px; height: 56px; margin: 0 -1rem; margin-bottom: 12px;
    }
    .top-bar .brand { color: #00D1FF; font-weight: 900; font-style: italic; font-size: 20px; letter-spacing: -1px; }
    .top-bar nav a { font-size: 13px; font-weight: 500; padding: 16px 0; margin: 0 12px; text-decoration: none; }
    .top-bar nav a.active { color: #00D1FF; border-bottom: 2px solid #00D1FF; }
    .top-bar nav a.inactive { color: #848E9C; }
    .top-bar nav a.inactive:hover { color: #fff; }
    .conn-badge {
        display: inline-flex; align-items: center; gap: 6px;
        background: #1E2329; border: 1px solid #2B3139; padding: 4px 10px; border-radius: 4px;
    }
    .conn-dot { width: 6px; height: 6px; border-radius: 50%; background: #44E092; animation: pulse 2s infinite; }
    @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.4; } }
    .conn-text { font-size: 10px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase; color: #848E9C; }

    /* Metric cards */
    .metric-card {
        background: #1A2123; border: 1px solid #3C494E; padding: 16px;
    }
    .metric-label { font-size: 11px; font-weight: 500; color: #859399; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }
    .metric-value { font-family: 'Space Grotesk', monospace; font-size: 32px; font-weight: 700; line-height: 1.2; letter-spacing: -0.02em; }
    .metric-bar { width: 100%; height: 3px; background: #090F12; margin-top: 8px; }
    .metric-bar-fill { height: 100%; background: #00D1FF; }
    .metric-sub { font-size: 10px; margin-top: 6px; display: flex; align-items: center; gap: 4px; }

    /* Hero */
    .hero {
        background: #1A2123; border: 1px solid #3C494E; padding: 24px;
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 16px; position: relative; overflow: hidden;
    }
    .hero .btc-icon { position: absolute; top: -10px; right: 10px; font-size: 120px; color: #fff; opacity: 0.04; font-family: 'Material Symbols Outlined'; }
    .live-badge { background: rgba(0,209,255,0.1); color: #00D1FF; font-size: 10px; font-weight: 700; padding: 2px 8px; display: inline-block; }
    .pair-label { font-size: 13px; font-weight: 600; color: #859399; margin-left: 8px; }
    .price-big { font-family: 'Space Grotesk', monospace; font-size: 48px; font-weight: 700; color: #fff; line-height: 1; }
    .price-change { font-family: 'Space Grotesk', monospace; font-size: 20px; color: #44E092; margin-left: 16px; }
    .pred-box {
        background: #0B0E11; border: 1px solid rgba(0,209,255,0.2); border-radius: 8px; padding: 16px 24px;
    }
    .pred-title { font-size: 10px; font-weight: 700; color: #00D1FF; text-transform: uppercase; letter-spacing: 2px; text-align: center; margin-bottom: 10px; }
    .pred-bounds { display: flex; align-items: center; gap: 24px; }
    .pred-bound-label { font-size: 10px; color: #859399; text-transform: uppercase; display: block; }
    .pred-bound-val { font-family: 'Space Grotesk', monospace; font-size: 20px; color: #fff; }
    .pred-divider { width: 1px; height: 32px; background: #3C494E; }

    /* Chart header */
    .chart-header {
        background: #242B2E; border-bottom: 1px solid #3C494E;
        padding: 8px 12px; display: flex; justify-content: space-between; align-items: center;
    }
    .chart-title { font-size: 13px; font-weight: 600; color: #fff; }
    .tf-btn { background: #090F12; border: 1px solid #3C494E; font-size: 10px; padding: 2px 8px; color: #859399; display: inline-block; margin-left: 4px; }
    .tf-btn.active { color: #00D1FF; }

    /* History */
    .hist-header {
        background: #242B2E; border-bottom: 1px solid #3C494E;
        padding: 8px 12px; display: flex; justify-content: space-between; align-items: center;
    }
    .hist-title { font-size: 13px; font-weight: 600; color: #fff; text-transform: uppercase; letter-spacing: 1px; }
    .hist-table { width: 100%; border-collapse: collapse; }
    .hist-table thead { background: #090F12; }
    .hist-table th { font-size: 10px; color: #859399; text-transform: uppercase; letter-spacing: 1px; padding: 8px; text-align: left; font-weight: 500; }
    .hist-table th:last-child { text-align: right; }
    .hist-table td { font-family: 'Space Grotesk', monospace; font-size: 13px; padding: 8px; border-bottom: 1px solid #2B3139; }
    .hist-table tr:hover { background: #1E2329; }
    .hist-table .time-col { color: #848E9C; }
    .hist-table .price-col { color: #fff; font-weight: 500; }
    .badge-hit { background: rgba(68,224,146,0.1); color: #44E092; border: 1px solid rgba(68,224,146,0.2); font-size: 9px; font-weight: 700; padding: 2px 6px; font-family: 'Inter', sans-serif; }
    .badge-miss { background: rgba(255,75,75,0.1); color: #FF4B4B; border: 1px solid rgba(255,75,75,0.2); font-size: 9px; font-weight: 700; padding: 2px 6px; font-family: 'Inter', sans-serif; }
    .badge-pending { background: rgba(132,142,156,0.1); color: #848E9C; border: 1px solid rgba(132,142,156,0.2); font-size: 9px; font-weight: 700; padding: 2px 6px; font-family: 'Inter', sans-serif; }

    /* Footer */
    .terminal-footer {
        border-top: 1px solid #3C494E; padding: 16px 0; margin-top: 12px;
        display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    }
    .footer-links a { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: #859399; text-decoration: none; margin-right: 24px; }
    .footer-links a:hover { color: #00D1FF; }
    .footer-ver { font-size: 11px; color: rgba(132,142,156,0.4); }

    /* Floating stats */
    .float-stats {
        position: fixed; bottom: 16px; right: 16px; z-index: 9999;
        display: flex; flex-direction: column; gap: 4px;
    }
    .float-pill {
        background: #242B2E; border: 1px solid rgba(0,209,255,0.2); padding: 6px 10px;
        font-size: 10px; font-weight: 700; letter-spacing: -0.3px; text-transform: uppercase;
        display: flex; align-items: center; gap: 6px; backdrop-filter: blur(8px);
    }
    .float-pill .material-symbols-outlined { font-size: 14px; }
    .cyan { color: #00D1FF; }
    .green { color: #44E092; }
</style>
""", unsafe_allow_html=True)

# ─── Fetch Data ──────────────────────────────────────────────────────────────

with st.spinner("Connecting to Binance..."):
    try:
        df = fetch_klines(symbol="BTCUSDT", interval="1h", limit=N_FETCH_BARS)
        if df.empty:
            st.error("Failed to fetch data from Binance.")
            st.stop()
    except Exception as e:
        st.error(f"Connection error: {e}")
        st.stop()

close_prices = df["close"].values
current_price = close_prices[-1]
prev_price = close_prices[-2] if len(close_prices) > 1 else current_price
price_change_pct = ((current_price - prev_price) / prev_price) * 100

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

backtest_metrics = get_backtest_metrics()

# ─── Top Navigation Bar ─────────────────────────────────────────────────────

st.markdown("""
<div class="top-bar">
    <div style="display:flex;align-items:center;gap:32px;">
        <span class="brand">AlphaI</span>
        <nav style="display:flex;align-items:center;">
            <a class="active" href="#">Dashboard</a>
            <a class="inactive" href="#">Backtests</a>
            <a class="inactive" href="#">Leaderboard</a>
            <a class="inactive" href="#">Docs</a>
        </nav>
    </div>
    <div style="display:flex;align-items:center;gap:12px;">
        <div class="conn-badge">
            <div class="conn-dot"></div>
            <span class="conn-text">Live Connection</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Metric Cards Row ───────────────────────────────────────────────────────

cov_val = backtest_metrics["coverage_95"] if backtest_metrics else 0
width_val = backtest_metrics["avg_width"] if backtest_metrics else 0
winkler_val = backtest_metrics["mean_winkler_95"] if backtest_metrics else 0

c1, c2, c3 = st.columns(3, gap="small")

with c1:
    cov_pct = cov_val * 100
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Backtest Coverage</div>
        <div class="metric-value cyan">{cov_val:.2f}</div>
        <div class="metric-bar"><div class="metric-bar-fill" style="width:{cov_pct:.0f}%"></div></div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg Range Width (1h)</div>
        <div class="metric-value" style="color:#fff">{fmt(width_val)}</div>
        <div class="metric-sub green">
            <span class="material-symbols-outlined" style="font-size:12px">trending_down</span>
            Narrower = better
        </div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Mean Winkler Score</div>
        <div class="metric-value" style="color:#4CD6FF">{winkler_val:,.1f}</div>
        <div class="metric-sub" style="color:#859399">Model Confidence: 95%</div>
    </div>
    """, unsafe_allow_html=True)

# ─── Hero: Live Price & Predicted Range ──────────────────────────────────────

sign = "+" if price_change_pct >= 0 else ""
change_color = "#44E092" if price_change_pct >= 0 else "#FF4B4B"

st.markdown(f"""
<div class="hero">
    <span class="btc-icon material-symbols-outlined">currency_bitcoin</span>
    <div style="z-index:1">
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">
            <span class="live-badge">LIVE</span>
            <span class="pair-label">BTC / USDT SPOT</span>
        </div>
        <div style="display:flex;align-items:baseline;">
            <span class="price-big">{fmt(current_price)}</span>
            <span class="price-change" style="color:{change_color}">{sign}{price_change_pct:.2f}%</span>
        </div>
    </div>
    <div class="pred-box" style="z-index:1">
        <div class="pred-title">Predicted Range — Next Hour</div>
        <div class="pred-bounds">
            <div>
                <span class="pred-bound-label">Lower Bound</span>
                <span class="pred-bound-val">{fmt(prediction['lower'])}</span>
            </div>
            <div class="pred-divider"></div>
            <div>
                <span class="pred-bound-label">Upper Bound</span>
                <span class="pred-bound-val">{fmt(prediction['upper'])}</span>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Chart + History Layout ──────────────────────────────────────────────────

col_chart, col_hist = st.columns([2, 1], gap="small")

with col_chart:
    st.markdown("""
    <div class="chart-header">
        <div style="display:flex;align-items:center;gap:12px;">
            <span class="chart-title">95% Confidence Interval Forecast</span>
            <div>
                <span class="tf-btn">1m</span>
                <span class="tf-btn active">1h</span>
                <span class="tf-btn">4h</span>
                <span class="tf-btn">1d</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    chart_df = df.tail(N_CHART_BARS).copy()
    next_bar_time = chart_df["open_time"].iloc[-1] + pd.Timedelta(hours=1)

    fig = go.Figure()

    # Candlestick chart
    fig.add_trace(go.Candlestick(
        x=chart_df["open_time"],
        open=chart_df["open"],
        high=chart_df["high"],
        low=chart_df["low"],
        close=chart_df["close"],
        increasing_line_color="#44E092",
        increasing_fillcolor="#44E092",
        decreasing_line_color="#FF4B4B",
        decreasing_fillcolor="#FF4B4B",
        name="BTCUSDT",
    ))

    # Prediction ribbon
    fig.add_trace(go.Scatter(
        x=[chart_df["open_time"].iloc[-1], next_bar_time, next_bar_time, chart_df["open_time"].iloc[-1]],
        y=[prediction["lower"], prediction["lower"], prediction["upper"], prediction["upper"]],
        fill="toself",
        fillcolor="rgba(0, 209, 255, 0.12)",
        line=dict(color="rgba(0, 209, 255, 0.4)", width=1),
        name="95% Predicted Range",
        hovertemplate=(
            f"<b>Prediction</b><br>"
            f"Lower: {fmt(prediction['lower'])}<br>"
            f"Upper: {fmt(prediction['upper'])}"
            "<extra></extra>"
        ),
    ))

    # Midpoint marker
    mid = (prediction["lower"] + prediction["upper"]) / 2
    fig.add_trace(go.Scatter(
        x=[next_bar_time], y=[mid],
        mode="markers",
        marker=dict(size=10, color="#00D1FF", symbol="diamond"),
        name="Predicted Mid", showlegend=False,
    ))

    fig.update_layout(
        template="plotly_dark",
        height=460,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#1A2123",
        plot_bgcolor="#0B0E11",
        xaxis=dict(
            gridcolor="rgba(43,49,57,0.6)", showgrid=True, rangeslider_visible=False,
        ),
        yaxis=dict(
            gridcolor="rgba(43,49,57,0.6)", showgrid=True, tickformat="$,.0f",
            side="right",
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            font=dict(size=10, color="#848E9C"),
        ),
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
    )

    st.plotly_chart(fig, width="stretch")

# ─── Prediction History (Right Column) ───────────────────────────────────────

with col_hist:
    st.markdown("""
    <div class="hist-header">
        <span class="hist-title">Prediction History</span>
        <span style="font-size:10px;color:#859399;">Recent Cycles</span>
    </div>
    """, unsafe_allow_html=True)

    # Persistence: load, update, save
    history = load_prediction_history()
    update_history_with_actuals(history, df)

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

    # Build history table HTML
    rows_html = ""
    for entry in reversed(history[-15:]):
        t = entry.get("target_time", "?")
        try:
            t_display = t[11:16] if len(t) > 16 else t[:16]
        except Exception:
            t_display = str(t)[:16]

        lower = entry.get("lower", 0)
        upper = entry.get("upper", 0)
        actual = entry.get("actual")
        hit = entry.get("hit")

        range_str = f"${lower:,.0f}-${upper:,.0f}"
        actual_str = f"${actual:,.2f}" if actual else "—"

        if hit is True:
            badge = '<span class="badge-hit">IN-RANGE</span>'
        elif hit is False:
            badge = '<span class="badge-miss">MISSED</span>'
        else:
            badge = '<span class="badge-pending">PENDING</span>'

        rows_html += f"""
        <tr>
            <td class="time-col">{t_display}</td>
            <td>{range_str}</td>
            <td class="price-col">{actual_str}</td>
            <td style="text-align:right">{badge}</td>
        </tr>"""

    st.markdown(f"""
    <div style="max-height:420px;overflow-y:auto;background:#1A2123;border:1px solid #3C494E;border-top:none;">
        <table class="hist-table">
            <thead><tr>
                <th>Time</th>
                <th>Predicted Range</th>
                <th>Result</th>
                <th style="text-align:right">Status</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>
    """, unsafe_allow_html=True)

    # Coverage stat
    resolved = [e for e in history if e.get("actual") is not None]
    if resolved:
        hist_cov = sum(1 for e in resolved if e.get("hit")) / len(resolved)
        st.markdown(f"""
        <div style="background:#1A2123;border:1px solid #3C494E;border-top:none;padding:8px 12px;">
            <span style="font-size:10px;color:#848E9C;">
                {len(resolved)} resolved · Coverage: {hist_cov:.1%} · Total: {len(history)}
            </span>
        </div>
        """, unsafe_allow_html=True)

# ─── Footer ──────────────────────────────────────────────────────────────────

now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

st.markdown(f"""
<div class="terminal-footer">
    <div style="display:flex;align-items:center;gap:12px;">
        <span style="font-size:11px;color:#859399;">AlphaI × Polaris Quantitative Challenge</span>
    </div>
    <div class="footer-links">
        <a href="#">Model Docs</a>
        <a href="#">API Reference</a>
        <span class="footer-ver">v1.0 · {now_utc}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Floating Stats ──────────────────────────────────────────────────────────

st.markdown(f"""
<div class="float-stats">
    <div class="float-pill">
        <span class="material-symbols-outlined cyan">bolt</span>
        <span style="color:#dde3e7">Vol: {prediction['volatility']:.4f}</span>
    </div>
    <div class="float-pill">
        <span class="material-symbols-outlined green">dns</span>
        <span style="color:#dde3e7">df: {prediction['df']:.1f} · LB: {prediction['lookback_used']}</span>
    </div>
</div>
""", unsafe_allow_html=True)
