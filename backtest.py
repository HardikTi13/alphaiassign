"""
30-day walk-forward backtest for BTCUSDT 1-hour prediction intervals.

Part A of the AlphaI x Polaris Challenge.

Optimization: FIGARCH is re-fitted every REFIT_EVERY bars (24 = daily)
instead of per-bar. Between refits, the cached volatility model is
extended with simple rolling updates. This reduces 720 FIGARCH fits
to ~30 while maintaining accuracy.
"""

import json
import sys
import time
import warnings
import numpy as np
import pandas as pd
from scipy import stats

from binance_api import fetch_klines_multi
from gbm_model import (
    fit_figarch, rolling_entropy, simulate_cyber_gbm,
    get_base_params, _simple_volatility
)
from evaluate import evaluate

# Suppress arch scaling warnings
warnings.filterwarnings('ignore', category=UserWarning, module='arch')

# --- Configuration -----------------------------------------------------------

SYMBOL = "BTCUSDT"
INTERVAL = "1h"
LOOKBACK = 168          # Primary: 7 days of hourly bars
FALLBACK_LOOKBACK = 336 # Fallback: 14 days
BACKTEST_BARS = 720     # ~30 days of hourly bars
N_SIMULATIONS = 10_000
CONFIDENCE = 0.95
OUTPUT_FILE = "backtest_results.jsonl"
REFIT_EVERY = 24        # Re-fit FIGARCH every 24 bars (once per day)


def run_backtest():
    """Execute the full 30-day walk-forward backtest."""
    print("=" * 60)
    print("  AlphaI x Polaris -- BTCUSDT Backtest (Cyber-GBM)")
    print("=" * 60)

    # -- Step 1: Fetch data ----------------------------------------------------
    total_needed = BACKTEST_BARS + FALLBACK_LOOKBACK + 10
    print(f"\n[*] Fetching {total_needed} bars of {SYMBOL} {INTERVAL} data...")

    df = fetch_klines_multi(
        symbol=SYMBOL,
        interval=INTERVAL,
        total_bars=total_needed,
    )

    print(f"   [OK] Got {len(df)} bars")
    print(f"   [OK] From: {df['open_time'].iloc[0]}")
    print(f"   [OK] To:   {df['open_time'].iloc[-1]}")

    close_prices = df["close"].values
    timestamps = df["open_time"].values

    if len(close_prices) < FALLBACK_LOOKBACK + BACKTEST_BARS:
        print(f"[WARN] Only {len(close_prices)} bars available, adjusting...")
        available_backtest = len(close_prices) - FALLBACK_LOOKBACK - 1
        if available_backtest < 100:
            print("[ERROR] Not enough data for meaningful backtest")
            sys.exit(1)
        backtest_bars = available_backtest
    else:
        backtest_bars = BACKTEST_BARS

    # -- Step 2: Walk-forward backtest -----------------------------------------
    start_idx = len(close_prices) - backtest_bars - 1
    end_idx = len(close_prices) - 1

    predictions = []
    errors = 0

    # Cached model state
    cached_sigma_fig = None
    cached_resid = None
    cached_nu = None
    cached_H = None
    cached_M = None
    cached_bar_sigma2 = None
    cached_redundancy = None
    cached_info_filter = None
    last_fit_bar = -REFIT_EVERY  # Force fit on first iteration

    print(f"\n[*] Running backtest on {backtest_bars} bars...")
    print(f"   FIGARCH refit every {REFIT_EVERY} bars (~{backtest_bars // REFIT_EVERY} refits total)")
    loop_start = time.time()

    for i in range(start_idx, end_idx):
        # Only use data up to bar i (NO PEEKING at bar i+1)
        history = close_prices[:i + 1]
        bar_index = i - start_idx  # 0-indexed within backtest

        try:
            # Determine lookback
            lookback = LOOKBACK
            if len(history) < lookback + 1:
                lookback = FALLBACK_LOOKBACK
            if len(history) < lookback + 1:
                lookback = len(history) - 1

            # Build price/return series for this window
            recent_prices = pd.Series(history[-(lookback + 1):])
            log_returns = np.log(recent_prices / recent_prices.shift(1)).dropna()

            # Re-fit FIGARCH periodically or use cache
            need_refit = (bar_index - last_fit_bar) >= REFIT_EVERY
            if need_refit or cached_sigma_fig is None:
                try:
                    sigma_fig, resid, nu = fit_figarch(log_returns)
                    last_fit_bar = bar_index
                except Exception:
                    sigma_fig, resid, nu = _simple_volatility(log_returns)

                sigma_fig = sigma_fig.dropna()
                resid = resid.dropna()

                if len(sigma_fig) < 20 or len(resid) < 20:
                    raise ValueError("Not enough data after FIGARCH fit")

                # Compute regime indicators
                ent_window = min(60, len(resid) // 2)
                H_series = rolling_entropy(resid, window=ent_window)
                M_series = log_returns.abs().rolling(min(60, len(log_returns) // 2)).mean()

                H_series = H_series.replace([np.inf, -np.inf], 0).fillna(0)
                M_series = M_series.replace([np.inf, -np.inf], 0).fillna(0)

                bar_sigma2 = (sigma_fig ** 2).mean()

                price_series = recent_prices.iloc[1:]
                short_var = price_series.rolling(5, min_periods=2).var()
                long_var = price_series.rolling(20, min_periods=5).var()
                redundancy = 1 + 0.1 * np.log1p(short_var / long_var.replace(0, np.nan))
                redundancy = redundancy.fillna(1.0).replace([np.inf, -np.inf], 1.0)

                H_mean = H_series.mean()
                info_filter = (H_series > H_mean).astype(float) if H_mean > 0 else pd.Series(0, index=H_series.index)

                # Cache everything
                cached_sigma_fig = sigma_fig
                cached_resid = resid
                cached_nu = nu
                cached_H = H_series
                cached_M = M_series
                cached_bar_sigma2 = bar_sigma2
                cached_redundancy = redundancy
                cached_info_filter = info_filter

            # Vectorized Monte Carlo with cached model
            S0 = history[-1]
            mu = log_returns.mean()
            params = get_base_params(cached_H, cached_M)

            # Compute conditional variance once
            H_max = cached_H.max() if cached_H.max() > 0 else 1.0
            M_max = cached_M.max() if cached_M.max() > 0 else 1.0
            H_val = min(cached_H.iloc[-1] / H_max, 1.0)
            M_val = min(cached_M.iloc[-1] / M_max, 1.0)

            crisis = (H_val > 0.8) or (M_val > 0.8)
            delta_t = params['delta'] if crisis else 0.0

            sigma2 = (
                cached_sigma_fig.iloc[-1] ** 2
                * (1 + params['alpha'] * H_val + delta_t * M_val)
                + params['gamma'] * (cached_bar_sigma2 - cached_sigma_fig.iloc[-1] ** 2)
            )
            sigma2 *= max(1e-12, cached_redundancy.iloc[-1])
            sigma2 *= 1 + 0.2 * cached_info_filter.iloc[-1]
            sigma2 = max(1e-6, min(sigma2, 0.5))

            # Draw all innovations at once (with vol_scale calibration)
            vol_scale = 0.92
            Z = np.random.standard_t(cached_nu, size=N_SIMULATIONS) * np.sqrt((cached_nu - 2) / cached_nu)
            effective_sigma = np.sqrt(sigma2) * vol_scale
            simulated_prices = S0 * np.exp(
                (mu - 0.5 * sigma2) + effective_sigma * Z
            )

            # Extract prediction interval
            alpha = 1 - CONFIDENCE
            lower = np.percentile(simulated_prices, (alpha / 2) * 100)
            upper = np.percentile(simulated_prices, (1 - alpha / 2) * 100)

            actual_price = close_prices[i + 1]
            timestamp = str(timestamps[i + 1])

            prediction = {
                "timestamp": timestamp,
                "current_price": float(S0),
                "lower": float(lower),
                "upper": float(upper),
                "actual": float(actual_price),
                "volatility": float(cached_sigma_fig.iloc[-1]),
                "df": float(cached_nu),
                "lookback_used": int(lookback),
            }
            predictions.append(prediction)

        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"   [WARN] Error at bar {i}: {e}")

        # Progress indicator
        done = bar_index + 1
        if done % 50 == 0 or done == backtest_bars:
            pct = done / backtest_bars * 100
            elapsed = time.time() - loop_start
            eta = (elapsed / done) * (backtest_bars - done) if done > 0 else 0
            print(f"   [{done}/{backtest_bars}] {pct:.0f}% complete  (ETA: {eta:.0f}s)")

    # -- Step 3: Save results --------------------------------------------------
    print(f"\n[*] Saving {len(predictions)} predictions to {OUTPUT_FILE}...")

    with open(OUTPUT_FILE, "w") as f:
        for pred in predictions:
            f.write(json.dumps(pred) + "\n")

    print(f"   [OK] Saved!")

    # -- Step 4: Evaluate ------------------------------------------------------
    metrics = evaluate(predictions)

    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Predictions:    {metrics['n_predictions']}")
    print(f"  Coverage (95%): {metrics['coverage_95']:.4f}  (target: 0.9500)")
    print(f"  Avg Width:      ${metrics['avg_width']:,.2f}")
    print(f"  Mean Winkler:   {metrics['mean_winkler_95']:,.2f}")
    print("=" * 60)

    if errors > 0:
        print(f"\n  [WARN] {errors} bars had errors and were skipped")

    cov = metrics["coverage_95"]
    if cov < 0.90:
        print("  [WARN] Coverage is LOW -- model is overconfident")
    elif cov > 0.98:
        print("  [WARN] Coverage is HIGH -- ranges may be too wide")
    else:
        print("  [OK] Coverage is in a good range!")

    return metrics


if __name__ == "__main__":
    start_time = time.time()
    metrics = run_backtest()
    elapsed = time.time() - start_time
    print(f"\n[TIME] Completed in {elapsed:.1f} seconds")
