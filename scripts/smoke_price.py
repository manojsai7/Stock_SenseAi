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
    data=get("/dashboard/"+s)
    assert data["symbol"]==s and len(data["data"])>50
    pred=get("/predictions/"+s+"/latest"+version)
    assert pred["symbol"]==s and pred["predicted_close"]>0
    assert pred["target_date"]>pred["latest_completed_session"]
    assert pred["last_close"]==next(r["close"] for r in data["data"] if r["date"]==pred["latest_completed_session"])
    report=get("/models/"+s+"/metrics"+version)
    assert report["metrics"]["CNN-LSTM"]==pred["metrics"]
    assert report["ledger"][-5:]==get("/predictions/"+s+"/verification"+version+"&limit=5")["ledger"]
    if s!="ATHERENERG.NS":
        study=get("/models/"+s+"/metrics"+version+"&study=paper")
        assert study["end"]<"2025-01-01"
    print(s,pred["target_date"],pred["predicted_close"],pred["data_status"],flush=True)


assert get("/system/health")["status"]=="healthy"
ready=get("/system/ready")
assert ready["status"]=="ready" and len(ready["price_models"])==6, ready
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(check, ready["price_models"]))
