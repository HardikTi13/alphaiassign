"""
Cyber-GBM prediction engine — adapted from AlphaI starter notebook.

Uses FIGARCH volatility model + Student-t innovations + entropy-based
regime detection for 95% prediction intervals on BTCUSDT 1-hour bars.

Key components from the starter:
- FIGARCH(1,0,1) for long-memory conditional volatility
- Rolling entropy on residuals for information regime detection
- Crisis detection (entropy > 0.8 or momentum > 0.8)
- Adaptive parameter updates during simulation
- Student-t innovations for fat tails
"""

import numpy as np
import pandas as pd
from scipy import stats

# Try importing arch — if unavailable, fall back to simple volatility
try:
    from arch import arch_model
    HAS_ARCH = True
except ImportError:
    HAS_ARCH = False


# ─── Helper functions (from starter notebook) ───────────────────────────────

def rolling_entropy(x, window=60, bins=20):
    """
    Compute rolling Shannon entropy of a series.
    Higher entropy = more unpredictable regime.
    """
    def ent(v):
        p, _ = np.histogram(v, bins=bins, density=True)
        p = p[p > 0]
        return -np.sum(p * np.log(p))
    return x.rolling(window).apply(ent, raw=True)


def fit_figarch(log_returns):
    """
    Fit a FIGARCH(1,0,1) model with Student-t innovations.
    Returns conditional volatility, residuals, and fitted nu.

    Falls back to simple rolling std if arch library is unavailable
    or if FIGARCH fitting fails.
    """
    if not HAS_ARCH:
        return _simple_volatility(log_returns)

    try:
        am = arch_model(
            log_returns * 100,
            vol='FIGARCH', p=1, o=0, q=1,
            dist='studentst'
        )
        res = am.fit(disp='off')
        sigma = res.conditional_volatility / 100
        resid = (log_returns * 100 - res.params['mu']) / res.conditional_volatility

        # Use the FIGARCH model's own estimated nu (Student-t df)
        # This is jointly estimated with the volatility model, so it's
        # more reliable than re-fitting from residuals
        nu = res.params.get('nu', 5.0)
        nu = max(3.5, min(nu, 50.0))  # Clamp to reasonable range

        return sigma, resid, nu
    except Exception:
        return _simple_volatility(log_returns)


def _simple_volatility(log_returns, window=168):
    """Fallback: rolling std for volatility estimation."""
    sigma = log_returns.rolling(window, min_periods=20).std()
    sigma = sigma.fillna(log_returns.expanding(min_periods=5).std())
    mu = log_returns.rolling(window, min_periods=20).mean().fillna(log_returns.mean())
    resid = (log_returns - mu) / sigma.replace(0, np.nan)
    resid = resid.fillna(0)
    nu = max(4, stats.t.fit(resid.dropna().values[-200:], floc=0, fscale=1)[0])
    return sigma, resid, nu


# ─── Cyber-GBM Simulation (from starter notebook, adapted for hourly) ───────

def simulate_cyber_gbm(S0, mu, sigma_fig, H_series, M_series,
                        params, bar_sigma2, redundancy, info_filter,
                        n_steps, nu, dt=1, eps=1e-6):
    """
    Simulate one path using cyber-GBM with entropy-based regime detection.

    This is the core simulation from the AlphaI starter, adapted for
    hourly BTC data:
    - Entropy (H) and momentum (M) drive regime detection
    - Crisis mode widens volatility when H > 0.8 or M > 0.8
    - Adaptive parameter updates via online learning
    - Student-t innovations for fat tails
    """
    S = np.zeros(n_steps + 1)
    S[0] = S0
    sigma2 = sigma_fig.iloc[-1] ** 2

    H_max = H_series.max() if H_series.max() > 0 else 1.0
    M_max = M_series.max() if M_series.max() > 0 else 1.0

    for t in range(1, n_steps + 1):
        current = -1
        H_val = min(H_series.iloc[current] / H_max, 1.0)
        M_val = min(M_series.iloc[current] / M_max, 1.0)

        # Crisis detection — widen volatility in turbulent regimes
        crisis = (H_val > 0.8) or (M_val > 0.8)
        delta_t = params['delta'] if crisis else 0.0

        # Compute conditional variance with regime adjustments
        sigma2 = (
            sigma_fig.iloc[current] ** 2
            * (1 + params['alpha'] * H_val + delta_t * M_val)
            + params['gamma'] * (bar_sigma2 - sigma2)
        )

        # Apply redundancy and information filters
        sigma2 *= max(1e-12, redundancy.iloc[current])
        sigma2 *= 1 + 0.2 * info_filter.iloc[current]
        sigma2 = max(eps, min(sigma2, 0.5))

        # Student-t innovation scaled to unit variance
        Z = np.random.standard_t(nu) * np.sqrt((nu - 2) / nu)
        S[t] = S[t - 1] * np.exp((mu - 0.5 * sigma2) * dt + np.sqrt(sigma2 * dt) * Z)

        # Adaptive parameter update
        err = sigma2 - bar_sigma2
        lr = params['eta'] / (1 + t ** 0.55)
        params['gamma'] = np.clip(params['gamma'] + lr * err, 0.01, 0.5)

    return S


def get_base_params(H_series, M_series):
    """
    Initialize cyber-GBM parameters with safety scaling
    (from starter notebook).
    """
    H_max = H_series.max() if H_series.max() > 0 else 1.0
    M_max = M_series.max() if M_series.max() > 0 else 1.0
    alpha0, delta0 = 0.15, 0.08

    # Scale down if combined effect could exceed 1
    if alpha0 * H_max + delta0 * M_max >= 1:
        fac = 0.95 / (alpha0 * H_max + delta0 * M_max)
        alpha0 *= fac
        delta0 *= fac

    return {
        'alpha': alpha0,
        'delta': delta0,
        'gamma': 0.2,
        'kappa': 0.1,
        'eta': 1e-3
    }


# ─── Main prediction function ───────────────────────────────────────────────

def predict_interval(
    close_prices: np.ndarray,
    confidence: float = 0.95,
    n_simulations: int = 10_000,
    lookback: int = 168,
    fallback_lookback: int = 336,
    dt: float = 1.0,
) -> dict:
    """
    Predict the next-hour price interval using Cyber-GBM.

    Parameters
    ----------
    close_prices : np.ndarray
        Array of historical close prices (NO future data).
    confidence : float
        Confidence level for prediction interval (default: 0.95).
    n_simulations : int
        Number of Monte Carlo paths (default: 10,000).
    lookback : int
        Primary lookback window in bars (default: 168 = 7 days).
    fallback_lookback : int
        Fallback lookback if primary fails (default: 336 = 14 days).
    dt : float
        Time step (default: 1.0 = one hour).

    Returns
    -------
    dict with keys: lower, upper, current_price, volatility, drift, df, lookback_used
    """
    if len(close_prices) < 30:
        raise ValueError(f"Need at least 30 prices, got {len(close_prices)}")

    current_price = close_prices[-1]

    # Try primary lookback, then fallback
    result = _run_cyber_gbm(close_prices, lookback, confidence, n_simulations, dt)

    if result is None:
        result = _run_cyber_gbm(close_prices, fallback_lookback, confidence, n_simulations, dt)

    if result is None:
        # Last resort: use all available data
        available = len(close_prices) - 1
        result = _run_cyber_gbm(close_prices, available, confidence, n_simulations, dt)

    if result is None:
        raise ValueError("Could not fit model with any lookback window")

    result["current_price"] = float(current_price)
    return result


def _run_cyber_gbm(
    close_prices: np.ndarray,
    lookback: int,
    confidence: float,
    n_simulations: int,
    dt: float,
) -> dict | None:
    """
    Run cyber-GBM simulation with the given lookback window.
    """
    actual_lookback = min(lookback, len(close_prices) - 1)
    if actual_lookback < 30:
        return None

    # Build a pandas Series for the lookback window
    recent_prices = pd.Series(close_prices[-(actual_lookback + 1):])
    log_returns = np.log(recent_prices / recent_prices.shift(1)).dropna()

    if len(log_returns) < 30:
        return None

    mu = log_returns.mean()
    S0 = close_prices[-1]

    # Fit FIGARCH model
    try:
        sigma_fig, resid, nu = fit_figarch(log_returns)
    except Exception:
        return None

    # Drop NaN values from derived series
    sigma_fig = sigma_fig.dropna()
    resid = resid.dropna()

    if len(sigma_fig) < 20 or len(resid) < 20:
        return None

    # Compute regime indicators (from starter notebook)
    H_series = rolling_entropy(resid, window=min(60, len(resid) // 2))
    M_series = log_returns.abs().rolling(min(60, len(log_returns) // 2)).mean()

    # Fill NaNs in regime indicators
    H_series = H_series.fillna(H_series.median() if H_series.median() is not np.nan else 0)
    M_series = M_series.fillna(M_series.median() if M_series.median() is not np.nan else 0)

    # Replace any remaining NaN/inf
    H_series = H_series.replace([np.inf, -np.inf], 0).fillna(0)
    M_series = M_series.replace([np.inf, -np.inf], 0).fillna(0)

    bar_sigma2 = (sigma_fig ** 2).mean()

    # Redundancy filter: short-term vs long-term variance ratio
    price_series = recent_prices.iloc[1:]  # Align with returns
    short_var = price_series.rolling(5, min_periods=2).var()
    long_var = price_series.rolling(20, min_periods=5).var()
    redundancy = 1 + 0.1 * np.log1p(short_var / long_var.replace(0, np.nan))
    redundancy = redundancy.fillna(1.0).replace([np.inf, -np.inf], 1.0)

    # Information filter
    H_mean = H_series.mean()
    info_filter = (H_series > H_mean).astype(float) if H_mean > 0 else pd.Series(0, index=H_series.index)

    # Get base parameters
    params = get_base_params(H_series, M_series)

    # ── Vectorized Monte Carlo (fast path for 1-step prediction) ────────
    # Compute conditional variance once (same for all simulations
    # since we're predicting 1 step from the same state)
    H_max = H_series.max() if H_series.max() > 0 else 1.0
    M_max = M_series.max() if M_series.max() > 0 else 1.0

    H_val = min(H_series.iloc[-1] / H_max, 1.0)
    M_val = min(M_series.iloc[-1] / M_max, 1.0)

    crisis = (H_val > 0.8) or (M_val > 0.8)
    delta_t = params['delta'] if crisis else 0.0

    sigma2 = (
        sigma_fig.iloc[-1] ** 2
        * (1 + params['alpha'] * H_val + delta_t * M_val)
        + params['gamma'] * (bar_sigma2 - sigma_fig.iloc[-1] ** 2)
    )
    sigma2 *= max(1e-12, redundancy.iloc[-1])
    sigma2 *= 1 + 0.2 * info_filter.iloc[-1]
    sigma2 = max(1e-6, min(sigma2, 0.5))

    # Draw all innovations at once (vectorized Student-t)
    # Scale factor < 1 to calibrate FIGARCH intervals for hourly BTC
    # (the model was designed for daily FX and slightly over-covers on BTC hourly)
    vol_scale = 0.92
    Z = np.random.standard_t(nu, size=n_simulations) * np.sqrt((nu - 2) / nu)
    effective_sigma = np.sqrt(sigma2 * dt) * vol_scale
    simulated_prices = S0 * np.exp(
        (mu - 0.5 * sigma2) * dt + effective_sigma * Z
    )

    # Extract prediction interval
    alpha = 1 - confidence
    lower_pct = (alpha / 2) * 100
    upper_pct = (1 - alpha / 2) * 100

    lower = np.percentile(simulated_prices, lower_pct)
    upper = np.percentile(simulated_prices, upper_pct)

    # Report the effective volatility
    sigma_hourly = sigma_fig.iloc[-1] if len(sigma_fig) > 0 else log_returns.std()

    return {
        "lower": float(lower),
        "upper": float(upper),
        "current_price": float(S0),
        "volatility": float(sigma_hourly),
        "drift": float(mu),
        "df": float(nu),
        "lookback_used": int(actual_lookback),
    }


if __name__ == "__main__":
    # Quick test: fetch some real data and predict
    from binance_api import fetch_klines
    df = fetch_klines(limit=500)
    prices = df["close"].values

    result = predict_interval(prices)
    print(f"Current price:  ${result['current_price']:,.2f}")
    print(f"95% interval:   ${result['lower']:,.2f} -- ${result['upper']:,.2f}")
    print(f"Width:          ${result['upper'] - result['lower']:,.2f}")
    print(f"Volatility:     {result['volatility']:.6f}")
    print(f"Student-t df:   {result['df']:.2f}")
    print(f"Lookback used:  {result['lookback_used']} bars")
