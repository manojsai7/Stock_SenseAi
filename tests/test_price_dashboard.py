from datetime import date, timedelta
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.services import price_service as service
from ml.price import DATA, WINDOW, FEATURES, VERSION, clean, scale, prices

client = TestClient(app)


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(service, "snapshots", {})
    def unavailable(symbol):
        raise TimeoutError("simulated outage")
    monkeypatch.setattr(service, "fetch", unavailable)


@pytest.mark.parametrize("symbol", list(service.locks))
def test_price_replay(symbol, offline, monkeypatch):
    frame = clean(pd.read_csv(DATA/f"{symbol}.csv")).dropna().reset_index(drop=True)
    last = date.fromisoformat(frame.Date.iloc[-1])
    monkeypatch.setattr(service.market,"get_latest_completed_trading_day",lambda:last)
    report = service.report(symbol)
    train, val, test = report["split"]
    assert train+val+test == len(frame)-WINDOW
    assert report["train_end"] < report["validation_end"] < report["test_start"]
    values = frame[FEATURES].to_numpy(float)
    np.testing.assert_allclose(values[:train+WINDOW].min(axis=0),report["min"])
    np.testing.assert_allclose(np.ptp(values[:train+WINDOW],axis=0),report["range"])
    # Recover every held-out prediction from the stored artifact and causal windows.
    windows=np.stack([values[i-WINDOW:i] for i in range(len(values)-test,len(values))])
    pred = prices(service.network(symbol)(scale(windows,report),training=False),report)
    np.testing.assert_allclose(pred,[r["CNN-LSTM"] for r in report["ledger"]],atol=.01)
    assert abs(np.mean(abs(pred-values[-test:,3]))-report["metrics"]["CNN-LSTM"]["mae"]) < .01
    chart=client.get(f"/api/dashboard/{symbol}").json()
    assert chart["stale"] and chart["previous_close"]==chart["data"][-2]["close"]
    uri=f"/api/predictions/{symbol}/latest?pipeline_version={VERSION}"
    f=client.get(uri).json()
    assert f["pipeline_version"]==VERSION and f["data_status"]=="CACHED"
    assert f["last_close"]==chart["data"][-1]["close"]
    assert f["target_date"]>str(last)
    assert np.isfinite(f["predicted_close"])
    monkeypatch.setattr(service.market,"get_latest_completed_trading_day",lambda:last+timedelta(days=5))
    assert client.get(uri).status_code==503
    monkeypatch.setattr(service.market,"get_latest_completed_trading_day",lambda:date.fromisoformat(frame.Date.iloc[-2]))
    assert client.get(uri).json()["predicted_close"]==pytest.approx(pred[-1],abs=.02)
    assert client.get(f"/api/predictions/{symbol}/verification?pipeline_version={VERSION}&limit=5").json()["ledger"]==report["ledger"][-5:]


def test_failure_isolation(offline,monkeypatch):
    assert client.get("/api/dashboard/UNKNOWN").status_code==404
    assert client.get("/api/stocks").status_code==200
    monkeypatch.setattr(service,"ready",lambda s:False)
    assert client.get("/api/dashboard/TCS.NS").json()["sections"]["forecast"]=="unavailable"
    assert client.get("/api/system/ready").json()["status"]=="not_ready"
    assert client.get("/api/system/health").status_code==200


def test_calendar():
    assert service.market.get_next_trading_day(date(2027,3,19))==date(2027,3,23)
    assert service.market.is_trading_day(date(2026,2,1))
    assert not service.market.is_trading_day(date(2026,1,15))

