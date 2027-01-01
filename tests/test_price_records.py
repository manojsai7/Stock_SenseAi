"""Use temporary copies for settlement and corruption scenarios."""
import json
from datetime import datetime
from unittest.mock import Mock
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.services import price_records as book
from ml.price import FEATURES, scale, prices

client = TestClient(app)
SYMBOL = "TCS.NS"
API = "/api/predictions/TCS.NS/records"


def clock(monkeypatch, value):
    t = book.market.tz.localize(datetime.fromisoformat(value))
    monkeypatch.setattr(book.market,"get_current_time",lambda:t)
    return t.isoformat()


@pytest.fixture
def issue(tmp_path,monkeypatch):
    original = json.loads(book.path_for(SYMBOL).read_text().splitlines()[0])
    monkeypatch.setattr(book,"DIRECTORY",tmp_path)
    clock(monkeypatch,"2027-01-01 19:10")
    return original


@pytest.mark.parametrize("symbol", book.prices.locks)
def test_issue_replays_exact_published_price(symbol):
    res = client.get(f"/api/predictions/{symbol}/records?inputs=true")
    assert res.status_code == 200
    data = res.json()
    assert data["scope"]=="prospective"
    row = next(r for r in data["records"] if r["current_model"])
    meta=book.prices.report(symbol)
    x=pd.DataFrame(row["inputs"])[FEATURES].to_numpy()
    pred=prices(book.prices.network(symbol)(scale(x,meta)[None],training=False),meta)[0]
    assert pred == pytest.approx(row["predicted_close"],abs=.006)
    assert "inputs" not in client.get(f"/api/predictions/{symbol}/records").json()["records"][0]


def test_record_once_then_score_once(issue,monkeypatch):
    stamp = issue["as_of"]
    mock = Mock(return_value={k:v for k,v in issue.items() if k!="event"})
    monkeypatch.setattr(book.prices,"forecast",mock)
    monkeypatch.setattr(book.prices,"snapshot",lambda _: (None,"Yahoo Finance",stamp))
    book.record(SYMBOL)
    book.record(SYMBOL)
    mock.assert_called_once()
    data=client.get(API).json()
    assert data["summary"]==dict(count=0,pending=1,awaiting_data=0)
    assert "absolute_error" not in data["records"][0]
    stamp=clock(monkeypatch,"2027-01-04 15:45")
    closes=pd.DataFrame({"Date":["2027-01-01","2027-01-04"],"Close":[2506,2508]})
    monkeypatch.setattr(book.prices,"snapshot",lambda _: (closes,"Yahoo Finance",stamp))
    book.record(SYMBOL)
    assert client.get(API).json()["summary"]["count"]==0
    stamp=clock(monkeypatch,"2027-01-05 10:00")
    book.record(SYMBOL)
    closes.loc[1,"Close"]=3000
    book.record(SYMBOL)
    result=client.get(API).json()
    assert len(book.path_for(SYMBOL).read_text().splitlines())==2
    assert result["records"][0]["signed_error"]==-1.36
    assert result["records"][0]["actual"]==2508
    summary=result["summary"]
    assert summary["count"]==1 and summary["wins"]==1 and summary["direction"]==100
    assert summary["mae"]==1.36 and summary["baseline_mae"]==2
    assert summary["mape"]==pytest.approx(136/2508)


@pytest.mark.parametrize("change",[
    {"generated_at":"2027-01-04T09:15:00+05:30"},
    {"target_date":"2027-01-05"}, {"data_status":"CACHED"},
    {"symbol":"INFY.NS"}, {"actual":2508}, {"inputs":[]}, {"predicted_close":-1}
])
def test_corruption_is_visible(issue,change):
    book.path_for(SYMBOL).write_text(json.dumps({**issue,**change}))
    assert client.get(API).status_code==503


def test_duplicate_or_orphan_events_fail_closed(issue):
    book.append(issue)
    book.append(issue)
    assert client.get(API).status_code==503
    book.path_for(SYMBOL).write_text(json.dumps(dict(event="settled",symbol=SYMBOL,target_date="2027-01-04")))
    assert client.get(API).status_code==503


@pytest.mark.parametrize("base,day", [(2506,"2027-01-05"),(1253,"2027-01-04")])
def test_missing_date_or_revised_price_never_substituted(issue,monkeypatch,base,day):
    book.append(issue)
    stamp=clock(monkeypatch,"2027-01-05 10:00")
    df=pd.DataFrame(dict(Date=["2027-01-01",day],Close=[base,2507]))
    monkeypatch.setattr(book.prices,"snapshot",lambda _: (df,"Yahoo Finance",stamp))
    assert book.record(SYMBOL)==["2027-01-04"]
    assert client.get(API).json()["summary"]==dict(count=0,pending=0,awaiting_data=1)


def test_no_retroactive_or_fallback_issue(issue,monkeypatch):
    monkeypatch.setattr(book.prices,"snapshot",lambda _: (None,"Cached history",issue["as_of"]))
    with pytest.raises(ValueError):
        book.record(SYMBOL)
    clock(monkeypatch,"2027-01-04 09:00")
    assert book.record(SYMBOL)==[]
    assert client.get(API).json()["records"]==[]
    assert client.get(API).json()["missing_sessions"]==["2027-01-04"]
    assert client.get("/api/predictions/BAD/records").status_code==404


def test_gap_count_uses_preopen_deadline_and_skips_weekends(monkeypatch):
    clock(monkeypatch,"2027-01-11 08:59")
    assert book.missing_sessions({"2027-01-04":{}})==[f"2027-01-0{i}" for i in range(5,9)]
    clock(monkeypatch,"2027-01-11 09:00")
    assert book.missing_sessions({})[-1]=="2027-01-11"


def test_old_versions_not_pooled(issue,monkeypatch):
    issue["model_hash"]="a"*64
    book.append(issue)
    book.append(dict(event="settled",symbol=SYMBOL,target_date="2027-01-04",
                     observed_date="2027-01-04",actual=2506,source="Yahoo Finance",
                     checked_at=clock(monkeypatch,"2027-01-04 16:30")))
    data=client.get(API).json()
    assert data["summary"]["count"]==0
    assert data["records"][0]["result"]=="loss"
    assert not data["records"][0]["direction_correct"]
    assert book.score(dict(actual=2506,last_close=2506,predicted_close=2506))["result"]=="tie"
