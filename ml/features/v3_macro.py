"""
StockSense AI V3 — Strictly Causal Multi-Scale Technical + Macro Context Features.

Extends V1's 7 stationary features cleanly in isolated V3 storage without altering
any V1/V2 frozen artifacts or schema contracts. All macro / US overnight leads
are joined strictly backward-in-time so no future bar is ever referenced.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

V3_WINDOW_SIZE = 30
V3_FEATURE_VERSION = "v3-macro-stationary-18"

V3_FEATURE_COLUMNS: List[str] = [
    "ret_1d",
    "ret_2d",
    "ret_5d",
    "ret_20d",
    "intraday_ret",
    "overnight_gap",
    "hl_range_ratio",
    "close_pos_in_range",
    "close_to_ma20",
    "close_to_ma50",
    "rsi_14_centered",
    "macd_hist_pct",
    "volatility_10_pct",
    "volume_zscore_20",
    "nifty_ret_1d",
    "excess_ret_1d",
    "sector_excess_5d",
    "india_vix_chg",
    "us_overnight_ret",
]

SECTOR_INDEX_MAP: Dict[str, str] = {
    "TCS.NS": "^CNXIT",
    "INFY.NS": "^CNXIT",
    "HDFCBANK.NS": "^NSEBANK",
    "ICICIBANK.NS": "^NSEBANK",
    "RELIANCE.NS": "^NSEI",
    "ATHERENERG.NS": "^NSEI",
}


def _normalize_date_series(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Date" not in out.columns:
        out = out.reset_index()
        if "index" in out.columns and "Date" not in out.columns:
            out = out.rename(columns={"index": "Date"})
    out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None).dt.normalize()
    out = out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
    return out


def fetch_macro_bundle(period: str = "10y", symbol: str = "RELIANCE.NS") -> Dict[str, pd.DataFrame]:
    """
    Fetches causal Indian benchmark (^NSEI), sector index, India VIX, and US Nasdaq (^IXIC).
    Degrades gracefully to empty DataFrames if an external index temporarily fails.
    """
    import yfinance as yf

    sector_sym = SECTOR_INDEX_MAP.get(symbol.strip().upper(), "^NSEI")
    tickers = {"nifty": "^NSEI", "vix": "^INDIAVIX", "us": "^IXIC"}
    if sector_sym != "^NSEI":
        tickers["sector"] = sector_sym

    bundle: Dict[str, pd.DataFrame] = {}
    for key, ticker in tickers.items():
        try:
            hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
            if hist is not None and not hist.empty:
                hist = _normalize_date_series(hist)
                bundle[key] = hist[["Date", "Close"]].copy()
            else:
                bundle[key] = pd.DataFrame(columns=["Date", "Close"])
        except Exception as exc:
            logger.warning(f"[V3 MACRO] Failed to fetch {ticker}: {exc}")
            bundle[key] = pd.DataFrame(columns=["Date", "Close"])

    if "sector" not in bundle:
        bundle["sector"] = bundle.get("nifty", pd.DataFrame(columns=["Date", "Close"])).copy()
    return bundle


def _compute_series_returns(df: pd.DataFrame, col_prefix: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", f"{col_prefix}_r1", f"{col_prefix}_r5"])
    clean = _normalize_date_series(df)
    clean[f"{col_prefix}_r1"] = clean["Close"].pct_change(1).fillna(0.0).clip(-0.25, 0.25)
    clean[f"{col_prefix}_r5"] = clean["Close"].pct_change(5).fillna(0.0).clip(-0.40, 0.40)
    return clean[["Date", f"{col_prefix}_r1", f"{col_prefix}_r5"]]


def compute_v3_features(
    raw_df: pd.DataFrame,
    symbol: str = "RELIANCE.NS",
    macro_bundle: Optional[Dict[str, pd.DataFrame]] = None,
    include_target: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Computes strictly causal 19 stationary technical + cross-market features.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Cannot compute V3 features from empty OHLCV DataFrame.")

    df = _normalize_date_series(raw_df)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)
    df = df[(df["Open"] > 0) & (df["Close"] > 0) & (df["High"] >= df["Low"])].reset_index(drop=True)

    c = df["Close"]
    o = df["Open"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"].fillna(0.0).clip(lower=0.0)

    # Multi-horizon returns
    df["ret_1d"] = c.pct_change(1)
    df["ret_2d"] = c.pct_change(2)
    df["ret_5d"] = c.pct_change(5)
    df["ret_20d"] = c.pct_change(20)

    # Candle microstructure
    prev_close = c.shift(1)
    df["intraday_ret"] = (c - o) / o.replace(0, np.nan)
    df["overnight_gap"] = (o - prev_close) / prev_close.replace(0, np.nan)
    df["hl_range_ratio"] = (h - l) / c.replace(0, np.nan)
    bar_span = (h - l).replace(0, np.nan)
    df["close_pos_in_range"] = ((c - l) / bar_span).fillna(0.5) - 0.5

    # Trend / Mean-reversion
    ma20 = c.rolling(20, min_periods=20).mean()
    ma50 = c.rolling(50, min_periods=50).mean()
    df["close_to_ma20"] = (c - ma20) / ma20.replace(0, np.nan)
    df["close_to_ma50"] = (c - ma50) / ma50.replace(0, np.nan)

    # RSI(14) centered around [-1, 1]
    delta = c.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(loss > 0, 100.0).fillna(50.0)
    df["rsi_14_centered"] = (rsi - 50.0) / 50.0

    # MACD histogram scaled by price
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist_pct"] = (macd - signal) / c.replace(0, np.nan)

    # Volatility & volume regime
    df["volatility_10_pct"] = df["ret_1d"].rolling(10, min_periods=10).std()
    log_vol = np.log1p(v)
    vol_mean = log_vol.rolling(20, min_periods=20).mean()
    vol_std = log_vol.rolling(20, min_periods=20).std().replace(0, np.nan)
    df["volume_zscore_20"] = ((log_vol - vol_mean) / vol_std).fillna(0.0).clip(-4.0, 4.0)

    # Cross-market macro joins (strictly backward / prior US date)
    macro = macro_bundle or {}
    nifty_ret = _compute_series_returns(macro.get("nifty"), "nifty")
    sector_ret = _compute_series_returns(macro.get("sector"), "sector")
    vix_ret = _compute_series_returns(macro.get("vix"), "vix")
    us_ret = _compute_series_returns(macro.get("us"), "us")

    if not nifty_ret.empty:
        df = pd.merge_asof(df, nifty_ret.sort_values("Date"), on="Date", direction="backward")
    else:
        df["nifty_r1"] = 0.0
    if not sector_ret.empty:
        df = pd.merge_asof(df, sector_ret.sort_values("Date"), on="Date", direction="backward")
    else:
        df["sector_r5"] = 0.0
    if not vix_ret.empty:
        df = pd.merge_asof(df, vix_ret.sort_values("Date"), on="Date", direction="backward")
    else:
        df["vix_r1"] = 0.0

    # STRICT ZERO-LOOKAHEAD FOR US MARKET: only use US closes strictly BEFORE NSE date `d`
    if not us_ret.empty:
        us_shifted = us_ret.sort_values("Date").copy()
        us_shifted["JoinDate"] = us_shifted["Date"] + pd.Timedelta(days=1)
        df = pd.merge_asof(
            df,
            us_shifted[["JoinDate", "us_r1"]].rename(columns={"JoinDate": "Date"}),
            on="Date",
            direction="backward",
        )
    else:
        df["us_r1"] = 0.0

    df["nifty_ret_1d"] = df["nifty_r1"].fillna(0.0)
    df["excess_ret_1d"] = df["ret_1d"].fillna(0.0) - df["nifty_ret_1d"]
    df["sector_excess_5d"] = df["ret_5d"].fillna(0.0) - df["sector_r5"].fillna(0.0)
    df["india_vix_chg"] = df["vix_r1"].fillna(0.0)
    df["us_overnight_ret"] = df["us_r1"].fillna(0.0)

    if include_target:
        df["target_close"] = c.shift(-1)
        df["target_date"] = df["Date"].shift(-1)
        df["target_return"] = (df["target_close"] - c) / c.replace(0, np.nan)
        df = df.dropna(subset=V3_FEATURE_COLUMNS + ["target_return", "target_close", "target_date"]).copy()
    else:
        df = df.dropna(subset=V3_FEATURE_COLUMNS).copy()

    # Winsorize extreme single-day ratio spikes inside features for numerical stability
    for col in ("ret_1d", "ret_2d", "ret_5d", "ret_20d", "intraday_ret", "overnight_gap", "excess_ret_1d", "sector_excess_5d", "us_overnight_ret"):
        df[col] = df[col].clip(-0.25, 0.25)

    return df.reset_index(drop=True), list(V3_FEATURE_COLUMNS)


def summarize_v3_window(X_scaled: np.ndarray) -> np.ndarray:
    """
    Constructs tabular factor summaries from a 3D scaled window tensor (N, 30, F)
    so gradient-boosted trees and ridge regressors see both latest values and temporal regime summaries.
    """
    last_step = X_scaled[:, -1, :]
    mean_5 = X_scaled[:, -5:, :].mean(axis=1)
    mean_20 = X_scaled[:, -20:, :].mean(axis=1)
    std_20 = X_scaled[:, -20:, :].std(axis=1)
    slope_5 = X_scaled[:, -1, :] - X_scaled[:, -5, :]
    return np.hstack([last_step, mean_5, mean_20, std_20, slope_5]).astype(np.float32)
