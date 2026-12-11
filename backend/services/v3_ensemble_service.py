"""
StockSense AI V3 — Multi-Stock Attentive CNN-BiLSTM + Macro-Regime Ensemble Service.

Serves the upgraded multi-scale CNN + Bidirectional LSTM + MultiHeadAttention +
Macro-Factor Ensemble across all 5 core NSE stocks (TCS, RELIANCE, INFY, HDFCBANK, ICICIBANK)
without mutating or bypassing the frozen V1 stationary models.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import keras
import numpy as np
import pandas as pd

from backend.core.cache import cache
from backend.core.config import settings
from backend.services.market_status_service import market_status_service
from ml.features.stationary import reconstruct_price_from_return
from ml.features.v3_macro import (
    SECTOR_INDEX_MAP,
    V3_FEATURE_COLUMNS,
    V3_WINDOW_SIZE,
    compute_v3_features,
    fetch_macro_bundle,
    summarize_v3_window,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
V3_MODELS_DIR = PROJECT_ROOT / "models_storage_v3"
if not V3_MODELS_DIR.exists():
    V3_MODELS_DIR = Path("models_storage_v3")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class V3EnsembleService:
    """Thread-safe lazy loader, SHA-256 verifier, and batched predictor for V3 models."""

    def __init__(self, models_dir: Path = V3_MODELS_DIR):
        self.models_dir = Path(models_dir)
        self._bundles: Dict[str, Dict[str, Any]] = {}

    def is_supported(self, symbol: str) -> bool:
        clean_sym = symbol.strip().upper().replace(".", "_")
        manifest = self.models_dir / clean_sym / "manifest_v3.json"
        return manifest.is_file()

    def _maybe_hydrate_hf_stub(self, fpath: Path) -> None:
        space_id = os.getenv("SPACE_ID")
        if not space_id or not fpath.is_file():
            return
        try:
            size = fpath.stat().st_size
            is_stub = size < 220
            if not is_stub and size < 2048:
                is_stub = fpath.read_bytes()[:32].startswith(b"version https://git-lfs")
            if not is_stub:
                return
            from huggingface_hub import hf_hub_download
            rel_path = fpath.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
            fpath.unlink(missing_ok=True)
            hf_hub_download(
                repo_id=space_id,
                repo_type="space",
                filename=rel_path,
                local_dir=str(PROJECT_ROOT),
            )
        except Exception as exc:
            logger.warning(f"[V3 HF-HYDRATE] Hydration notice for {fpath.name}: {exc}")

    def _load_bundle(self, symbol: str) -> Dict[str, Any]:
        clean = symbol.strip().upper()
        if clean in self._bundles:
            return self._bundles[clean]

        clean_dir = self.models_dir / clean.replace(".", "_")
        manifest_path = clean_dir / "manifest_v3.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"V3 ensemble artifacts unavailable for {clean}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifacts = manifest.get("artifacts", {})
        resolved: Dict[str, Path] = {}
        for role, entry in artifacts.items():
            fpath = clean_dir / entry["file"]
            self._maybe_hydrate_hf_stub(fpath)
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing V3 artifact {fpath.name} for {clean}")
            if _file_sha256(fpath) != entry.get("sha256"):
                raise ValueError(f"SHA-256 checksum mismatch for {fpath.name} in {clean} V3 artifacts")
            resolved[role] = fpath

        nn_model = keras.models.load_model(resolved["nn_model"])
        gbdt_model = None
        try:
            with resolved["gbdt_model"].open("rb") as f:
                gbdt_model = pickle.load(f)
        except Exception as exc:
            logger.warning(f"[V3] Optional GBDT unpickle fallback for {clean}: {exc}")
        with resolved["ridge_model"].open("rb") as f:
            ridge_model = pickle.load(f)
        with resolved["feature_scaler"].open("rb") as f:
            feature_scaler = pickle.load(f)
        with resolved["target_scaler"].open("rb") as f:
            target_scaler = pickle.load(f)
        metadata = json.loads(resolved["metadata"].read_text(encoding="utf-8"))

        bundle = {
            "manifest": manifest,
            "metadata": metadata,
            "nn_model": nn_model,
            "gbdt_model": gbdt_model,
            "ridge_model": ridge_model,
            "feature_scaler": feature_scaler,
            "target_scaler": target_scaler,
        }
        self._bundles[clean] = bundle
        return bundle

    def get_macro_bundle_cached(self, symbol: str, as_of_key: str) -> Dict[str, pd.DataFrame]:
        sector_idx = SECTOR_INDEX_MAP.get(symbol.strip().upper(), "^NSEI")
        cache_key = f"v3-macro:{sector_idx}:{as_of_key}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached
        macro = fetch_macro_bundle(period="2y", symbol=symbol)
        cache.set(cache_key, macro, ttl=settings.PREDICTION_CACHE_TTL)
        return macro

    def _predict_batch_returns(self, bundle: Dict[str, Any], X_scaled: np.ndarray) -> np.ndarray:
        nn_model = bundle["nn_model"]
        if callable(nn_model) and not hasattr(nn_model, "_is_test_double"):
            try:
                nn_raw = np.asarray(nn_model(X_scaled, training=False), dtype=float).reshape(-1)
            except Exception:
                nn_raw = np.asarray(nn_model.predict(X_scaled, verbose=0), dtype=float).reshape(-1)
        else:
            nn_raw = np.asarray(nn_model.predict(X_scaled, verbose=0), dtype=float).reshape(-1)
        nn_ret = bundle["target_scaler"].inverse_transform(nn_raw.reshape(-1, 1)).flatten()

        X_tab = summarize_v3_window(X_scaled)
        ridge_ret = np.asarray(bundle["ridge_model"].predict(X_tab), dtype=float).reshape(-1)

        weights = bundle["metadata"].get("ensemble_weights", {"nn": 0.5, "gbdt": 0.3, "ridge": 0.2})
        w_nn = float(weights.get("nn", 0.5))
        w_gb = float(weights.get("gbdt", 0.3))
        w_ri = float(weights.get("ridge", 0.2))
        bias = float(bundle["metadata"].get("validation_median_bias_offset", 0.0))

        if bundle["gbdt_model"] is not None:
            gbdt_ret = np.asarray(bundle["gbdt_model"].predict(X_tab), dtype=float).reshape(-1)
            blended = (w_nn * nn_ret) + (w_gb * gbdt_ret) + (w_ri * ridge_ret) - bias
        else:
            denom = max(w_nn + w_ri, 1e-6)
            blended = ((w_nn / denom) * nn_ret) + ((w_ri / denom) * ridge_ret) - bias
        return np.clip(blended, -0.05, 0.05)

    def compute_oot_and_next_forecast(
        self,
        symbol: str,
        completed_df: pd.DataFrame,
        training_cutoff: Optional[str] = None,
        macro_bundle: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, Any]:
        """
        Evaluates V3 over all post-cutoff completed bars in `completed_df` AND produces
        the live next-trading-day forecast from the final 30-day window.
        """
        clean = symbol.strip().upper()
        bundle = self._load_bundle(clean)
        meta = bundle["metadata"]
        cutoff = training_cutoff or meta.get("training_cutoff", "2026-10-07")

        as_of_str = str(pd.to_datetime(completed_df["Date"]).max())[:10]
        macro = macro_bundle if macro_bundle is not None else self.get_macro_bundle_cached(clean, as_of_str)

        feat_df, feat_cols = compute_v3_features(
            completed_df, symbol=clean, macro_bundle=macro, include_target=False
        )
        if len(feat_df) < V3_WINDOW_SIZE:
            raise ValueError(
                f"Insufficient V3 warmup rows ({len(feat_df)}) for {clean}; need at least {V3_WINDOW_SIZE}."
            )

        vals = feat_df[feat_cols].to_numpy(dtype=np.float32)
        n_features = vals.shape[1]
        scaled_vals = bundle["feature_scaler"].transform(vals).reshape(vals.shape)
        scaled_vals = np.clip(scaled_vals, -6.0, 6.0).astype(np.float32)

        windows: List[np.ndarray] = []
        end_indices: List[int] = []
        is_next_flag: List[bool] = []

        for end_idx in range(V3_WINDOW_SIZE - 1, len(feat_df)):
            if end_idx == len(feat_df) - 1:
                windows.append(scaled_vals[end_idx - V3_WINDOW_SIZE + 1 : end_idx + 1])
                end_indices.append(end_idx)
                is_next_flag.append(True)
            else:
                t_date = feat_df["Date"].iloc[end_idx + 1].strftime("%Y-%m-%d")
                if t_date > cutoff:
                    windows.append(scaled_vals[end_idx - V3_WINDOW_SIZE + 1 : end_idx + 1])
                    end_indices.append(end_idx)
                    is_next_flag.append(False)

        if not windows:
            return {"metadata": meta, "oot_by_target_date": {}, "next_forecast": None}

        X_batch = np.asarray(windows, dtype=np.float32)
        pred_rets = self._predict_batch_returns(bundle, X_batch)

        oot_by_date: Dict[str, Dict[str, Any]] = {}
        next_forecast: Optional[Dict[str, Any]] = None

        for idx, end_idx in enumerate(end_indices):
            pred_ret = float(pred_rets[idx])
            prev_close = float(feat_df["Close"].iloc[end_idx])
            pred_close = round(reconstruct_price_from_return(prev_close, pred_ret), 2)
            delta = pred_close - prev_close
            pred_dir = "BULLISH" if delta > 0.05 else ("BEARISH" if delta < -0.05 else "FLAT")

            if is_next_flag[idx]:
                latest_completed = pd.to_datetime(feat_df["Date"].iloc[end_idx]).date()
                target_day = market_status_service.get_next_trading_day(latest_completed)
                next_forecast = {
                    "symbol": clean,
                    "model_id": meta.get("model_id", "stocksense-v3-attentive-ensemble"),
                    "architecture": meta.get("architecture", "MultiScale-CNN + BiLSTM + MultiHeadAttention"),
                    "training_cutoff": cutoff,
                    "latest_completed_session": latest_completed.strftime("%Y-%m-%d"),
                    "target_date": target_day.strftime("%Y-%m-%d"),
                    "last_close": round(prev_close, 2),
                    "predicted_close": pred_close,
                    "expected_change": round(pred_close - prev_close, 2),
                    "expected_change_pct": round(pred_ret * 100.0, 2),
                    "predicted_return": round(pred_ret, 6),
                    "direction": pred_dir,
                    "features_count": n_features,
                    "ensemble_weights": meta.get("ensemble_weights"),
                    "validation_metrics_pre_cutoff": meta.get("validation_metrics_pre_cutoff"),
                }
            else:
                t_date = feat_df["Date"].iloc[end_idx + 1].strftime("%Y-%m-%d")
                actual_close = float(feat_df["Close"].iloc[end_idx + 1])
                abs_err = round(abs(pred_close - actual_close), 2)
                naive_err = round(abs(prev_close - actual_close), 2)
                pct_err = round((abs_err / actual_close) * 100.0, 3) if actual_close > 0 else 0.0
                actual_delta = actual_close - prev_close
                actual_dir = "BULLISH" if actual_delta > 0.05 else ("BEARISH" if actual_delta < -0.05 else "FLAT")
                oot_by_date[t_date] = {
                    "predicted_close": pred_close,
                    "predicted_return_pct": round(pred_ret * 100.0, 3),
                    "predicted_direction": pred_dir,
                    "absolute_error": abs_err,
                    "signed_error": round(pred_close - actual_close, 2),
                    "percentage_error": pct_err,
                    "beats_naive": abs_err < naive_err,
                    "within_1pct": pct_err <= 1.0,
                    "within_2pct": pct_err <= 2.0,
                    "direction_correct": pred_dir == actual_dir,
                }

        return {
            "metadata": meta,
            "oot_by_target_date": oot_by_date,
            "next_forecast": next_forecast,
        }


v3_ensemble_service = V3EnsembleService()
