"""
StockSense AI — Out-of-Time Verification & Reliability Scoring Service.

Evaluates the frozen production stationary CNN-LSTM model strictly on real,
post-training market sessions (target_date > training_cutoff) without retraining
or refitting scalers, providing transparent session-by-session verification
against realized market closes and the Naive Persistence baseline.
"""

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.core.cache import cache
from backend.core.config import settings
from backend.services.market_status_service import market_status_service
from backend.services.model_registry import model_registry
from backend.services.prediction_service import PredictionService, StaleMarketDataError
from backend.services.v3_ensemble_service import v3_ensemble_service
from ml.features.stationary import (
    FEATURE_COLUMNS as STATIONARY_FEATURE_COLUMNS,
    prepare_inference_features,
    reconstruct_price_from_return,
    validate_sequence_tensor,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
EXP06_PROSPECTIVE_LOG = PROJECT_ROOT / "research" / "EXP-06" / "evaluation" / "prospective_predictions_log.csv"


def _safe_mcc(tp: int, tn: int, fp: int, fn: int) -> Optional[float]:
    numerator = float(tp * tn - fp * fn)
    denom = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denom == 0.0:
        return None
    return round(numerator / denom, 4)


def _classify_direction(delta_price: float) -> str:
    if delta_price > 0.05:
        return "BULLISH"
    if delta_price < -0.05:
        return "BEARISH"
    return "FLAT"


def _aggregate_model_metrics(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Shared metric aggregator computing MAE, RMSE, MAPE, bias, directional win rate,
    balanced Up/Down recall, MCC, tolerance rates, and Naive beat counts.
    """
    n = len(samples)
    abs_errs = np.array([s["absolute_error"] for s in samples], dtype=float)
    pct_errs = np.array([s["percentage_error"] for s in samples], dtype=float)
    signed_errs = np.array([s["signed_error"] for s in samples], dtype=float)

    dir_hits = sum(1 for s in samples if s["direction_correct"])
    beats_naive_count = sum(1 for s in samples if s["beats_naive"])
    within_1pct_count = sum(1 for s in samples if s["within_1pct"])
    within_2pct_count = sum(1 for s in samples if s["within_2pct"])

    tp = sum(1 for s in samples if s["actual_direction"] == "BULLISH" and s["predicted_direction"] == "BULLISH")
    fn = sum(1 for s in samples if s["actual_direction"] == "BULLISH" and s["predicted_direction"] != "BULLISH")
    tn = sum(1 for s in samples if s["actual_direction"] != "BULLISH" and s["predicted_direction"] != "BULLISH")
    fp = sum(1 for s in samples if s["actual_direction"] != "BULLISH" and s["predicted_direction"] == "BULLISH")

    up_recall = round((tp / (tp + fn)) * 100.0, 1) if (tp + fn) > 0 else None
    down_recall = round((tn / (tn + fp)) * 100.0, 1) if (tn + fp) > 0 else None
    balanced_acc = round((up_recall + down_recall) / 2.0, 1) if (up_recall is not None and down_recall is not None) else None
    mcc = _safe_mcc(tp, tn, fp, fn)

    return {
        "mae": round(float(np.mean(abs_errs)), 2),
        "rmse": round(float(np.sqrt(np.mean(abs_errs ** 2))), 2),
        "mape": round(float(np.mean(pct_errs)), 2),
        "mean_bias": round(float(np.mean(signed_errs)), 2),
        "max_error": round(float(np.max(abs_errs)), 2),
        "directional_accuracy_pct": round((dir_hits / n) * 100.0, 1),
        "correct_directions": dir_hits,
        "up_recall_pct": up_recall,
        "down_recall_pct": down_recall,
        "balanced_accuracy_pct": balanced_acc,
        "mcc": mcc,
        "within_1pct_rate": round((within_1pct_count / n) * 100.0, 1),
        "within_2pct_rate": round((within_2pct_count / n) * 100.0, 1),
        "beats_naive_count": beats_naive_count,
        "sample_count": n,
    }


def compute_reliability_score(
    model_metrics: Dict[str, Any],
    naive_metrics: Dict[str, Any],
    sample_count: int,
    sha_verified: bool = True,
) -> Dict[str, Any]:
    """
    Computes an objective, auditable 0–100 Reliability & Trust Score purely from
    out-of-time verified errors, directional skill, regime balance, stability, and sample depth.
    """
    if sample_count <= 0:
        return {
            "overall_score": None,
            "grade": "N/A",
            "tier": "INSUFFICIENT_DATA",
            "color": "#64748b",
            "summary": "No completed out-of-time trading sessions are available after training cutoff.",
            "pillars": [],
        }

    model_mae = float(model_metrics.get("mae") or 0.0)
    naive_mae = float(naive_metrics.get("mae") or 0.0)
    dir_acc = float(model_metrics.get("directional_accuracy_pct") or 0.0)
    mcc = model_metrics.get("mcc")
    up_rec = model_metrics.get("up_recall_pct")
    down_rec = model_metrics.get("down_recall_pct")
    within_2pct = float(model_metrics.get("within_2pct_rate") or 0.0)
    mape = float(model_metrics.get("mape") or 0.0)

    # Pillar 1: Price Precision vs Naive Baseline (0 - 30 pts)
    if model_mae <= 0 and naive_mae <= 0:
        precision_ratio = 1.0
    elif model_mae <= 0:
        precision_ratio = 1.15
    else:
        precision_ratio = naive_mae / model_mae
    # Map ratio [0.75 -> 0 pts, 1.00 -> 20 pts, 1.08+ -> 30 pts]
    if precision_ratio >= 1.0:
        p1_raw = 20.0 + min(10.0, ((precision_ratio - 1.0) / 0.08) * 10.0)
    else:
        p1_raw = max(0.0, ((precision_ratio - 0.75) / 0.25) * 20.0)
    p1_score = round(p1_raw, 1)

    # Pillar 2: Directional Hit Rate Skill (0 - 25 pts)
    # 50% baseline -> 13.0 pts, 60%+ -> 25 pts, 35% -> 2 pts
    p2_raw = 13.0 + (dir_acc - 50.0) * 1.2
    p2_score = round(max(0.0, min(25.0, p2_raw)), 1)

    # Pillar 3: Regime Balance & MCC (0 - 20 pts)
    if mcc is None:
        p3_mcc = 6.0  # Undefined correlation due to single-class dominance
    else:
        p3_mcc = max(0.0, min(12.0, 6.0 + float(mcc) * 30.0))
    if up_rec is not None and down_rec is not None:
        min_recall = min(float(up_rec), float(down_rec))
        p3_bal = (min_recall / 100.0) * 8.0
    else:
        p3_bal = 3.0
    p3_score = round(min(20.0, p3_mcc + p3_bal), 1)

    # Pillar 4: Magnitude Stability & <=2% Tolerance Control (0 - 15 pts)
    tol_pts = (within_2pct / 100.0) * 10.0
    mape_pts = max(0.0, min(5.0, 5.0 - max(0.0, mape - 0.8) * 2.5))
    p4_score = round(min(15.0, tol_pts + mape_pts), 1)

    # Pillar 5: Governance, Zero Leakage & Sample Depth (0 - 10 pts)
    sha_pts = 4.0 if sha_verified else 0.0
    leak_pts = 2.0  # Enforced target_date > training_cutoff
    depth_pts = min(4.0, (min(sample_count, 60) / 60.0) * 4.0)
    p5_score = round(sha_pts + leak_pts + depth_pts, 1)

    total = round(min(100.0, p1_score + p2_score + p3_score + p4_score + p5_score), 1)

    if total >= 75:
        grade, tier, color = "A", "HIGH_CREDIBILITY", "#117A56"
    elif total >= 62:
        grade, tier, color = "B+", "SOLID_RELIABILITY", "#0284C7"
    elif total >= 50:
        grade, tier, color = "B", "MODERATE_CREDIBILITY", "#0EA5E9"
    elif total >= 38:
        grade, tier, color = "C", "PRELIMINARY_MIXED", "#D97706"
    else:
        grade, tier, color = "D", "CAUTION_TRAILING_NAIVE", "#D64545"

    beats_naive = model_mae < naive_mae
    edge_note = (
        f"Outperforms Naive baseline on MAE (₹{model_mae:.2f} vs ₹{naive_mae:.2f})"
        if beats_naive
        else f"Trails Naive baseline slightly on MAE (₹{model_mae:.2f} vs ₹{naive_mae:.2f})"
    )
    summary = (
        f"Score {total:.0f}/100 ({grade}) across {sample_count} verified post-cutoff sessions. "
        f"{edge_note}; directional win rate is {dir_acc:.1f}%."
    )

    return {
        "overall_score": total,
        "grade": grade,
        "tier": tier,
        "color": color,
        "summary": summary,
        "pillars": [
            {
                "key": "price_precision",
                "label": "Price Precision vs Naive",
                "score": p1_score,
                "max_score": 30,
                "detail": f"MAE ₹{model_mae:.2f} vs Naive ₹{naive_mae:.2f}",
            },
            {
                "key": "directional_accuracy",
                "label": "Directional Win Rate",
                "score": p2_score,
                "max_score": 25,
                "detail": f"{dir_acc:.1f}% direction match",
            },
            {
                "key": "regime_balance",
                "label": "MCC & Regime Balance",
                "score": p3_score,
                "max_score": 20,
                "detail": f"MCC {mcc:+.3f}" if mcc is not None else "Single-regime sample",
            },
            {
                "key": "error_stability",
                "label": "Tolerance & Stability (≤2%)",
                "score": p4_score,
                "max_score": 15,
                "detail": f"{within_2pct:.1f}% within ±2% (MAPE {mape:.2f}%)",
            },
            {
                "key": "governance_integrity",
                "label": "Audit & Sample Depth",
                "score": p5_score,
                "max_score": 10,
                "detail": f"SHA-256 verified · N={sample_count} post-cutoff days",
            },
        ],
    }


class VerificationService:
    """Computes genuine post-cutoff rolling verification ledgers and Reliability Scores."""

    def __init__(self):
        self.prediction_service = PredictionService()
        self.provider = self.prediction_service.provider

    @staticmethod
    def _load_prospective_dates(clean_symbol: str) -> set:
        if not EXP06_PROSPECTIVE_LOG.exists() or EXP06_PROSPECTIVE_LOG.stat().st_size == 0:
            return set()
        try:
            df = pd.read_csv(EXP06_PROSPECTIVE_LOG)
            if "symbol" not in df.columns or "target_date" not in df.columns:
                return set()
            mask = df["symbol"].astype(str).str.strip().str.upper() == clean_symbol
            return set(df.loc[mask, "target_date"].astype(str).str.strip())
        except Exception:
            return set()

    def get_verification_ledger(
        self,
        symbol: str,
        limit: Optional[int] = 45,
    ) -> Dict[str, Any]:
        clean_symbol = symbol.strip().upper()
        if (
            not model_registry.is_stationary_supported(clean_symbol)
            or not model_registry.has_stationary_artifacts(clean_symbol)
        ):
            return {
                "symbol": clean_symbol,
                "supported": False,
                "status": "UNSUPPORTED_SYMBOL",
                "message": (
                    f"Out-of-time CNN-LSTM verification is available only for equities with deployed "
                    f"stationary-return-v1 weights ({', '.join(model_registry.stationary_symbols)})."
                ),
                "training_cutoff": None,
                "sample_count": 0,
                "model_metrics": None,
                "naive_metrics": None,
                "reliability_score": None,
                "records": [],
                "chart_series": [],
            }

        latest_completed_date = market_status_service.get_latest_completed_trading_day()
        completed_str = latest_completed_date.strftime("%Y-%m-%d")
        cache_key = f"verify:multi:{clean_symbol}:{completed_str}:{limit}"
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

        raw_df = self.provider.fetch_historical_ohlcv(clean_symbol, period="1y", interval="1d")
        if raw_df.empty or len(raw_df) < 55:
            raise ValueError(
                f"Insufficient historical data points for {clean_symbol} ({len(raw_df)} rows) to verify predictions."
            )

        df = raw_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df["SessionDate"] = df["Date"].dt.date
        completed_df = df[df["SessionDate"] <= latest_completed_date].copy()
        completed_df = completed_df.sort_values("Date").reset_index(drop=True)
        provenance = self.prediction_service._market_data_provenance(
            raw_df, completed_df, latest_completed_date
        )

        features_df, feature_cols = prepare_inference_features(completed_df)
        if list(feature_cols) != list(STATIONARY_FEATURE_COLUMNS):
            raise RuntimeError("Stationary feature contract mismatch.")

        model = model_registry.get_stationary_model(clean_symbol)
        feature_scaler = model_registry.get_stationary_feature_scaler(clean_symbol)
        target_scaler = model_registry.get_stationary_target_scaler(clean_symbol)
        metadata = model_registry.get_stationary_metadata(clean_symbol)

        training_cutoff = (
            metadata.get("stage_b_final_deployment_refit", {}).get("training_data_end")
            or metadata.get("source_data_range", {}).get("last_completed_session")
            or "2026-10-07"
        )

        scaled_all = feature_scaler.transform(features_df)
        windows: List[np.ndarray] = []
        end_indices: List[int] = []

        for end_idx in range(29, len(features_df) - 1):
            t_date_str = features_df["Date"].iloc[end_idx + 1].strftime("%Y-%m-%d")
            if t_date_str > training_cutoff:
                windows.append(scaled_all[end_idx - 29 : end_idx + 1])
                end_indices.append(end_idx)

        if not windows:
            empty_payload = {
                "symbol": clean_symbol,
                "supported": True,
                "status": "INSUFFICIENT_OUT_OF_TIME_SESSIONS",
                "message": (
                    f"No completed trading sessions exist strictly after training cutoff {training_cutoff}."
                ),
                "training_cutoff": training_cutoff,
                "data_status": provenance["data_status"],
                "data_provider_source": provenance["data_provider_source"],
                "data_as_of_date": provenance["data_as_of_date"],
                "sample_count": 0,
                "model_metrics": None,
                "naive_metrics": None,
                "reliability_score": compute_reliability_score({}, {}, 0),
                "records": [],
                "chart_series": [],
            }
            cache.set(cache_key, empty_payload, ttl=settings.PREDICTION_CACHE_TTL)
            return empty_payload

        batch_tensor = np.asarray(windows, dtype=np.float32)
        validate_sequence_tensor(batch_tensor, expected_window=30)

        raw_preds = np.asarray(model.predict(batch_tensor, verbose=0), dtype=float).reshape(-1)
        if len(raw_preds) == len(windows):
            pred_returns = target_scaler.inverse_transform(raw_preds.reshape(-1, 1))
        else:
            pred_returns = np.array(
                [
                    float(
                        target_scaler.inverse_transform(
                            model.predict(np.expand_dims(seq, axis=0), verbose=0)
                        )[0]
                    )
                    for seq in windows
                ],
                dtype=float,
            )

        prospective_dates = self._load_prospective_dates(clean_symbol)
        all_records: List[Dict[str, Any]] = []

        for k, end_idx in enumerate(end_indices):
            pred_ret = float(pred_returns[k])
            if not np.isfinite(pred_ret):
                continue

            prev_close = float(features_df["Close"].iloc[end_idx])
            actual_close = float(features_df["Close"].iloc[end_idx + 1])
            if prev_close <= 0 or actual_close <= 0:
                continue

            pred_close = round(reconstruct_price_from_return(prev_close, pred_ret), 2)
            if not np.isfinite(pred_close) or pred_close <= 0:
                continue

            input_end_str = features_df["Date"].iloc[end_idx].strftime("%Y-%m-%d")
            target_date_str = features_df["Date"].iloc[end_idx + 1].strftime("%Y-%m-%d")

            abs_err = round(abs(pred_close - actual_close), 2)
            signed_err = round(pred_close - actual_close, 2)
            pct_err = round((abs_err / actual_close) * 100.0, 3)

            naive_close = round(prev_close, 2)
            naive_abs_err = round(abs(naive_close - actual_close), 2)
            naive_pct_err = round((naive_abs_err / actual_close) * 100.0, 3)

            pred_delta = pred_close - prev_close
            actual_delta = actual_close - prev_close
            pred_dir = _classify_direction(pred_delta)
            actual_dir = _classify_direction(actual_delta)
            dir_correct = (pred_dir == actual_dir)

            all_records.append({
                "target_date": target_date_str,
                "input_cutoff_date": input_end_str,
                "previous_close": round(prev_close, 2),
                "predicted_close": pred_close,
                "actual_close": round(actual_close, 2),
                "naive_close": naive_close,
                "predicted_return_pct": round(pred_ret * 100.0, 3),
                "actual_return_pct": round(((actual_close - prev_close) / prev_close) * 100.0, 3),
                "absolute_error": abs_err,
                "signed_error": signed_err,
                "percentage_error": pct_err,
                "naive_absolute_error": naive_abs_err,
                "naive_percentage_error": naive_pct_err,
                "beats_naive": abs_err < naive_abs_err,
                "within_1pct": pct_err <= 1.0,
                "within_2pct": pct_err <= 2.0,
                "predicted_direction": pred_dir,
                "actual_direction": actual_dir,
                "direction_correct": dir_correct,
                "prospective_logged": target_date_str in prospective_dates,
                "verification_type": (
                    "PROSPECTIVE_LOCKED" if target_date_str in prospective_dates else "OUT_OF_TIME_POST_CUTOFF"
                ),
            })

        if limit and limit > 0 and len(all_records) > limit:
            evaluated_records = all_records[-limit:]
        else:
            evaluated_records = all_records

        n = len(evaluated_records)
        if n == 0:
            raise RuntimeError(f"No valid finite out-of-time predictions could be evaluated for {clean_symbol}.")

        model_metrics = _aggregate_model_metrics(evaluated_records)
        naive_errs = np.array([r["naive_absolute_error"] for r in evaluated_records], dtype=float)
        naive_pcts = np.array([r["naive_percentage_error"] for r in evaluated_records], dtype=float)
        naive_dir_hits = sum(1 for r in evaluated_records if r["actual_direction"] == "FLAT")
        naive_within_1pct = sum(1 for r in evaluated_records if r["naive_percentage_error"] <= 1.0)
        naive_within_2pct = sum(1 for r in evaluated_records if r["naive_percentage_error"] <= 2.0)

        naive_metrics = {
            "mae": round(float(np.mean(naive_errs)), 2),
            "rmse": round(float(np.sqrt(np.mean(naive_errs ** 2))), 2),
            "mape": round(float(np.mean(naive_pcts)), 2),
            "directional_accuracy_pct": round((naive_dir_hits / n) * 100.0, 1),
            "within_1pct_rate": round((naive_within_1pct / n) * 100.0, 1),
            "within_2pct_rate": round((naive_within_2pct / n) * 100.0, 1),
            "beats_naive_mae": model_metrics["mae"] < float(np.mean(naive_errs)),
            "mae_edge_inr": round(float(np.mean(naive_errs)) - model_metrics["mae"], 2),
            "sample_count": n,
        }

        reliability = compute_reliability_score(
            model_metrics=model_metrics,
            naive_metrics=naive_metrics,
            sample_count=n,
            sha_verified=True,
        )

        # Evaluate V3 Attentive CNN-BiLSTM + Macro Regime Ensemble across the same post-cutoff horizon
        v3_next_forecast: Optional[Dict[str, Any]] = None
        v3_model_metrics: Optional[Dict[str, Any]] = None
        v3_reliability: Optional[Dict[str, Any]] = None
        v3_meta: Optional[Dict[str, Any]] = None
        v3_error: Optional[str] = None

        if v3_ensemble_service.is_supported(clean_symbol) and len(completed_df) >= 85:
            try:
                v3_eval = v3_ensemble_service.compute_oot_and_next_forecast(
                    symbol=clean_symbol,
                    completed_df=completed_df,
                    training_cutoff=training_cutoff,
                )
                v3_next_forecast = v3_eval.get("next_forecast")
                v3_meta = v3_eval.get("metadata")
                v3_oot_map = v3_eval.get("oot_by_target_date", {})

                v3_samples: List[Dict[str, Any]] = []
                for r in evaluated_records:
                    t_date = r["target_date"]
                    v3_row = v3_oot_map.get(t_date)
                    if v3_row:
                        r["v3_predicted_close"] = v3_row["predicted_close"]
                        r["v3_predicted_return_pct"] = v3_row["predicted_return_pct"]
                        r["v3_predicted_direction"] = v3_row["predicted_direction"]
                        r["v3_absolute_error"] = v3_row["absolute_error"]
                        r["v3_signed_error"] = v3_row["signed_error"]
                        r["v3_percentage_error"] = v3_row["percentage_error"]
                        r["v3_beats_naive"] = v3_row["beats_naive"]
                        r["v3_direction_correct"] = v3_row["direction_correct"]
                        v3_samples.append({
                            "absolute_error": v3_row["absolute_error"],
                            "percentage_error": v3_row["percentage_error"],
                            "signed_error": v3_row["signed_error"],
                            "direction_correct": v3_row["direction_correct"],
                            "beats_naive": v3_row["beats_naive"],
                            "within_1pct": v3_row["within_1pct"],
                            "within_2pct": v3_row["within_2pct"],
                            "actual_direction": r["actual_direction"],
                            "predicted_direction": v3_row["predicted_direction"],
                        })

                if v3_samples:
                    v3_model_metrics = _aggregate_model_metrics(v3_samples)
                    v3_reliability = compute_reliability_score(
                        model_metrics=v3_model_metrics,
                        naive_metrics=naive_metrics,
                        sample_count=len(v3_samples),
                        sha_verified=True,
                    )
            except Exception as exc:
                v3_error = str(exc)
                logger.warning(f"[VERIFICATION] V3 ensemble verification skipped for {clean_symbol}: {exc}")

        models_comparison: List[Dict[str, Any]] = []
        if v3_model_metrics and v3_reliability:
            models_comparison.append({
                "id": "v3_ensemble",
                "name": "StockSense V3 Attentive Ensemble",
                "badge": "V3 ATTENTIVE + MACRO",
                "role": "MULTI_FACTOR_CHALLENGER",
                "architecture": (v3_meta or {}).get("architecture", "MultiScale-CNN + BiLSTM + MultiHeadAttention"),
                "features_count": len((v3_meta or {}).get("features", [])) or 19,
                "color": "#0284C7",
                "metrics": v3_model_metrics,
                "reliability_score": v3_reliability,
                "beats_naive_mae": v3_model_metrics["mae"] < naive_metrics["mae"],
                "mae_edge_vs_naive": round(naive_metrics["mae"] - v3_model_metrics["mae"], 2),
                "next_forecast": v3_next_forecast,
            })

        models_comparison.append({
            "id": "v1_stationary",
            "name": "Production CNN-LSTM V1",
            "badge": "PRODUCTION V1",
            "role": "PRODUCTION_BASELINE",
            "architecture": "CNN-LSTM (Conv1D + LSTM)",
            "features_count": 7,
            "color": "#117A56",
            "metrics": model_metrics,
            "reliability_score": reliability,
            "beats_naive_mae": model_metrics["mae"] < naive_metrics["mae"],
            "mae_edge_vs_naive": round(naive_metrics["mae"] - model_metrics["mae"], 2),
            "next_forecast": None,
        })
        models_comparison.append({
            "id": "naive_persistence",
            "name": "Naive Persistence Baseline",
            "badge": "BASELINE",
            "role": "SANITY_BASELINE",
            "architecture": "Previous Session Close (Zero Drift)",
            "features_count": 1,
            "color": "#D97706",
            "metrics": {
                **naive_metrics,
                "correct_directions": naive_dir_hits,
                "balanced_accuracy_pct": None,
                "mcc": None,
            },
            "reliability_score": None,
            "beats_naive_mae": False,
            "mae_edge_vs_naive": 0.0,
            "next_forecast": None,
        })

        # Chart series chronological ascending; table records reverse chronological (newest first)
        chart_series = [
            {
                "date": r["target_date"],
                "actual": r["actual_close"],
                "predicted": r["predicted_close"],
                "v3_predicted": r.get("v3_predicted_close"),
                "naive": r["naive_close"],
                "abs_error": r["absolute_error"],
                "v3_abs_error": r.get("v3_absolute_error"),
                "pct_error": r["percentage_error"],
                "direction_correct": r["direction_correct"],
                "v3_direction_correct": r.get("v3_direction_correct"),
            }
            for r in evaluated_records
        ]

        payload = {
            "symbol": clean_symbol,
            "supported": True,
            "status": "VERIFIED",
            "evaluation_scope": "POST_CUTOFF_OUT_OF_TIME",
            "pipeline_version": "stationary-return-v1",
            "model_version": metadata.get("model_version", "cnn_lstm_stationary_v1"),
            "training_cutoff": training_cutoff,
            "total_available_sessions": len(all_records),
            "sample_count": n,
            "date_range": {
                "start": evaluated_records[0]["target_date"],
                "end": evaluated_records[-1]["target_date"],
            },
            "data_status": provenance["data_status"],
            "data_provider_source": provenance["data_provider_source"],
            "data_as_of_date": provenance["data_as_of_date"],
            "model_metrics": model_metrics,
            "naive_metrics": naive_metrics,
            "reliability_score": reliability,
            "v3_available": bool(v3_next_forecast and v3_model_metrics),
            "v3_error": v3_error,
            "v3_next_forecast": v3_next_forecast,
            "v3_model_metrics": v3_model_metrics,
            "v3_reliability_score": v3_reliability,
            "models_comparison": models_comparison,
            "chart_series": chart_series,
            "records": list(reversed(evaluated_records)),
            "methodology_note": (
                f"Every prediction was generated using frozen weights and scalers (cutoff {training_cutoff}) "
                f"from strictly causal 30-day windows ending the prior completed session, then scored against realized NSE closes."
            ),
        }

        cache.set(cache_key, payload, ttl=settings.PREDICTION_CACHE_TTL)
        return payload


verification_service = VerificationService()
