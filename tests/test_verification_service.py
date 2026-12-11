from datetime import date, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.core.cache import cache
from backend.main import app
from backend.services.prediction_service import PredictionService, StaleMarketDataError
from backend.services.verification_service import (
    VerificationService,
    compute_reliability_score,
)
from ml.features.stationary import FEATURE_COLUMNS

client = TestClient(app)


class FakeProvider:
    def __init__(self, frame):
        self.frame = frame

    def fetch_historical_ohlcv(self, symbol, period="1y", interval="1d"):
        return self.frame.copy()


class FakeFeatureScaler:
    def transform(self, frame):
        return frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)


class FakeTargetScaler:
    def inverse_transform(self, values):
        return np.asarray(values, dtype=float).reshape(-1)


class DeterministicFakeModel:
    def predict(self, tensor, verbose=0):
        # Predict a small positive return (+0.4%) for every sequence window
        return np.full((len(tensor), 1), 0.004, dtype=float)


def _generate_bars(start: str = "2026-07-01", periods: int = 100) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=periods)
    np.random.seed(7)
    close = 2500.0 + np.cumsum(np.random.normal(1.2, 12.0, size=len(dates)))
    df = pd.DataFrame({
        "Date": dates,
        "Open": close * 0.997,
        "High": close * 1.012,
        "Low": close * 0.988,
        "Close": close,
        "Volume": np.full(len(dates), 1_500_000.0),
    })
    df.attrs["data_source"] = "UnitTestProvider"
    df.attrs["source_status"] = "ONLINE"
    return df


def test_verification_excludes_pre_cutoff_sessions_and_scores_post_cutoff(monkeypatch):
    bars = _generate_bars(start="2026-07-01", periods=105)
    latest_date = bars["Date"].iloc[-1].date()
    # Set training cutoff inside the post-warmup window so ~25 sessions are strictly out-of-time
    cutoff_date = bars["Date"].iloc[-26].strftime("%Y-%m-%d")

    service = VerificationService()
    service.provider = FakeProvider(bars)
    service.prediction_service.provider = service.provider
    cache.clear()

    from backend.services import verification_service as vs_mod

    monkeypatch.setattr(vs_mod.market_status_service, "get_latest_completed_trading_day", lambda: latest_date)
    monkeypatch.setattr(vs_mod.model_registry, "is_stationary_supported", lambda s: s == "TCS.NS")
    monkeypatch.setattr(vs_mod.model_registry, "has_stationary_artifacts", lambda s: s == "TCS.NS")
    monkeypatch.setattr(vs_mod.model_registry, "get_stationary_model", lambda _: DeterministicFakeModel())
    monkeypatch.setattr(vs_mod.model_registry, "get_stationary_feature_scaler", lambda _: FakeFeatureScaler())
    monkeypatch.setattr(vs_mod.model_registry, "get_stationary_target_scaler", lambda _: FakeTargetScaler())
    monkeypatch.setattr(
        vs_mod.model_registry,
        "get_stationary_metadata",
        lambda _: {"model_version": "cnn_lstm_stationary_v1", "stage_b_final_deployment_refit": {"training_data_end": cutoff_date}},
    )

    res = service.get_verification_ledger("TCS.NS", limit=20)

    assert res["supported"] is True
    assert res["status"] == "VERIFIED"
    assert res["training_cutoff"] == cutoff_date
    assert res["total_available_sessions"] == 25
    assert res["sample_count"] == 20
    assert len(res["records"]) == 20
    assert len(res["chart_series"]) == 20

    # Strict out-of-time invariant: every verified target_date must be > training_cutoff
    assert all(r["target_date"] > cutoff_date for r in res["records"])
    assert res["records"][0]["target_date"] >= res["records"][-1]["target_date"]  # Reverse chronological for ledger

    score = res["reliability_score"]
    assert 0.0 <= score["overall_score"] <= 100.0
    assert len(score["pillars"]) == 5
    assert res["model_metrics"]["sample_count"] == 20
    assert "mae_edge_inr" in res["naive_metrics"]


def test_verification_returns_clean_unsupported_for_ather_and_custom_symbols():
    service = VerificationService()
    cache.clear()

    res_ather = service.get_verification_ledger("ATHERENERG.NS")
    assert res_ather["supported"] is False
    assert res_ather["status"] == "UNSUPPORTED_SYMBOL"
    assert res_ather["records"] == []

    res_custom = service.get_verification_ledger("UNKNOWN_TICKER.NS")
    assert res_custom["supported"] is False
    assert res_custom["records"] == []


def test_reliability_score_handles_zero_and_degenerate_inputs():
    empty_score = compute_reliability_score({}, {}, sample_count=0)
    assert empty_score["overall_score"] is None
    assert empty_score["tier"] == "INSUFFICIENT_DATA"

    # Model beating naive and strong MCC scores higher than trailing naive with bad MCC
    strong = compute_reliability_score(
        model_metrics={
            "mae": 10.0,
            "directional_accuracy_pct": 62.0,
            "mcc": 0.24,
            "up_recall_pct": 65.0,
            "down_recall_pct": 58.0,
            "within_2pct_rate": 92.0,
            "mape": 0.75,
        },
        naive_metrics={"mae": 11.2},
        sample_count=45,
        sha_verified=True,
    )
    weak = compute_reliability_score(
        model_metrics={
            "mae": 13.0,
            "directional_accuracy_pct": 41.0,
            "mcc": -0.08,
            "up_recall_pct": 85.0,
            "down_recall_pct": 12.0,
            "within_2pct_rate": 60.0,
            "mape": 2.1,
        },
        naive_metrics={"mae": 10.5},
        sample_count=15,
        sha_verified=True,
    )
    assert strong["overall_score"] > weak["overall_score"]
    assert 0 <= strong["overall_score"] <= 100
    assert 0 <= weak["overall_score"] <= 100


def test_get_model_metrics_does_not_leak_tcs_for_unknown_symbol():
    svc = PredictionService()
    with pytest.raises(FileNotFoundError):
        svc.get_model_metrics("NONEXISTENT_STOCK.NS")


def test_verification_endpoint_stale_data_returns_503():
    from backend.api.prediction_routes import verification_service as route_ver_svc
    bars = _generate_bars(start="2026-07-01", periods=80)
    stale_expected = date(2026, 12, 11)
    cache.clear()

    with patch.object(route_ver_svc.provider, "fetch_historical_ohlcv", return_value=bars), \
         patch("backend.services.verification_service.market_status_service.get_latest_completed_trading_day", return_value=stale_expected):
        resp = client.get("/api/predictions/TCS.NS/verification?limit=20")

    assert resp.status_code == 503
    assert "stale" in resp.json()["detail"].lower()


def test_v3_ensemble_supports_all_five_core_equities_and_rejects_tamper(tmp_path):
    from pathlib import Path
    import shutil
    from backend.services.v3_ensemble_service import V3EnsembleService

    svc = V3EnsembleService()
    for sym in ("TCS.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"):
        assert svc.is_supported(sym) is True
    assert svc.is_supported("ATHERENERG.NS") is False

    # Copy TCS V3 bundle and corrupt metadata file to test SHA-256 tamper protection
    src = Path("models_storage_v3/TCS_NS")
    dst = tmp_path / "TCS_NS"
    shutil.copytree(src, dst)
    (dst / "metadata_v3.json").write_text('{"tampered": true}', encoding="utf-8")

    tampered_svc = V3EnsembleService(models_dir=tmp_path)
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        tampered_svc._load_bundle("TCS.NS")


def test_multi_model_comparison_works_for_non_reliance_stocks():
    bars = _generate_bars(start="2026-04-01", periods=160)
    latest_date = bars["Date"].iloc[-1].date()
    cache.clear()

    from backend.api.prediction_routes import pred_service as route_pred_svc, verification_service as route_ver_svc
    with patch.object(route_pred_svc.provider, "fetch_historical_ohlcv", return_value=bars), \
         patch.object(route_ver_svc.provider, "fetch_historical_ohlcv", return_value=bars), \
         patch.object(route_ver_svc.prediction_service.provider, "fetch_historical_ohlcv", return_value=bars), \
         patch("backend.services.prediction_service.market_status_service.get_latest_completed_trading_day", return_value=latest_date), \
         patch("backend.services.verification_service.market_status_service.get_latest_completed_trading_day", return_value=latest_date), \
         patch("backend.services.v3_ensemble_service.fetch_macro_bundle", return_value={}):
        resp = client.get("/api/predictions/INFY.NS/multi-model")

    assert resp.status_code == 200
    data = resp.json()
    assert data["symbol"] == "INFY.NS"
    assert data["supported"] is True
    assert data["v1_next_forecast"]["predicted_close"] > 0
    assert data["v3_next_forecast"]["predicted_close"] > 0
    model_ids = {m["id"] for m in data["models_comparison"]}
    assert {"v3_ensemble", "v1_stationary", "naive_persistence"}.issubset(model_ids)
