"""Check a deployed API with real HTTP requests. Uses Python standard library only."""
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import sys
import json

base=sys.argv[1].rstrip("/")+"/api"
version="?pipeline_version=cnn-lstm-price-v1"


def get(path):
    with urlopen(base+path,timeout=55) as response:
        return json.load(response)


def check(s):
    current=get("/forecast/"+s)
    study=get("/research/"+s)
    history=get("/forecast/"+s+"/history")
    assert current["predicted_close"]>0 and current["symbol"]==s
    assert study["model_hash"]==history["model_hash"] and len(study["metrics"])==11
    if current["recorded"]:
        assert current["predicted_close"]==history["records"][0]["predicted_close"]
    bars=get("/market/"+s+"/candles?period=1D")
    assert bars["interval"]=="5m" and len(bars["data"])>=1 and bars["observed_at"]
    data=get("/dashboard/"+s)
    assert data["symbol"]==s and len(data["data"])>50
    pred=get("/predictions/"+s+"/latest"+version)
    assert pred["symbol"]==s and pred["predicted_close"]>0
    assert pred["target_date"]>pred["latest_completed_session"]
    assert pred["last_close"]==next(r["close"] for r in data["data"] if r["date"]==pred["latest_completed_session"])
    report=get("/models/"+s+"/metrics"+version)
    book=get("/predictions/"+s+"/records?inputs=true")
    assert book["scope"]=="prospective" and book["symbol"]==s
    assert book["model_hash"]==pred["model_hash"]==report["model_hash"]
    assert book["records"] and all(len(r["inputs"]) in (30,60) for r in book["records"])
    assert len({r["target_date"] for r in book["records"]})==len(book["records"])
    assert book["summary"]["count"]==sum(r["status"]=="settled" and r["current_model"] for r in book["records"])
    for r in book["records"]:
        if r["status"]!="settled":
            assert "actual" not in r and "absolute_error" not in r
        if r["target_date"]==pred["target_date"] and r["current_model"]:
            assert r["predicted_close"]==pred["predicted_close"]
    assert report["metrics"]["CNN-LSTM"]==pred["metrics"]
    assert report["ledger"][-5:]==get("/predictions/"+s+"/verification"+version+"&limit=5")["ledger"]
    if s!="ATHERENERG.NS":
        study=get("/models/"+s+"/metrics"+version+"&study=paper")
        assert study["end"]<"2025-01-01"
    print(s,pred["target_date"],pred["predicted_close"],pred["data_status"],book["summary"],flush=True)


assert get("/system/health")["status"]=="healthy"
assert len(get("/market/overview")["quotes"])==6
ready=get("/system/ready")
assert ready["status"]=="ready" and len(ready["price_models"])==6, ready
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(check, ready["price_models"]))
