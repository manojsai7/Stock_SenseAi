"""Dependency-free release gate for GitHub Actions and local builds."""
from pathlib import Path
import json
import hashlib
import statistics

root = Path(__file__).resolve().parents[1]
symbols = ["RELIANCE","TCS","INFY","HDFCBANK","ICICIBANK","ATHERENERG"]
index = json.loads((root/"frontend/public/demo/index.json").read_text())
assert sorted(index)==sorted(symbols)
for ticker in symbols:
    sym=ticker+".NS"
    folder=root/"models_study"/sym
    meta=json.loads((folder/"model.json").read_text())
    study=json.loads((folder/"report.json").read_text())
    assert meta["symbol"]==study["symbol"]==sym
    for f,h in {**meta["files"],"report.json":meta["report_hash"]}.items():
        assert hashlib.sha256((folder/f).read_bytes()).hexdigest()==h
    rows=study["ledger"]
    assert len(rows)==study["test_count"]==len(set(r["date"] for r in rows))
    assert all(s["train_end"]<s["validation_end"]<s["test_start"]<=s["test_end"] for s in study["splits"])
    for name,score in study["metrics"].items():
        assert abs(statistics.mean(abs(r["actual"]-r[name]) for r in rows)-score["mae"])<1e-6
    assert min((v["mae"],k) for k,v in study["metrics"].items() if v["eligible"])[1]==meta["name"]==study["selected"]
    issued, settled = set(), set()
    for line in (root/"data/price_records"/(sym+".jsonl")).read_text().splitlines():
        row=json.loads(line)
        assert row["symbol"]==sym
        day=row["target_date"]
        if row["event"]=="issued":
            assert day not in issued and len(row["inputs"]) in (30,60) and "actual" not in row
            assert row["latest_completed_session"]==row["inputs"][-1]["Date"]<day
            issued.add(day)
        else:
            assert row["event"]=="settled" and day in issued and day not in settled
            assert row["observed_date"]==day and row["actual"]>0
            settled.add(day)
    assert issued
    for study in ["current","paper"]:
        if ticker=="ATHERENERG" and study=="paper":
            continue
        folder=root/"models_price"/study/sym
        report=json.loads((folder/"report.json").read_text())
        assert report["symbol"]==sym and report["pipeline_version"]=="cnn-lstm-price-v1"
        for file,key in [(folder/"model.keras","model_hash"),(root/"data/price"/(sym+".csv"),"data_hash")]:
            assert hashlib.sha256(file.read_bytes()).hexdigest()==report[key], file
        ledger=report["ledger"]
        assert len(ledger)==report["split"][2]
        assert report["train_end"]<report["validation_end"]<ledger[0]["date"]
        assert ledger[-1]["date"]==report["end"]
        for name,metrics in report["metrics"].items():
            mae=statistics.mean(abs(r["actual"]-r[name]) for r in ledger)
            assert abs(mae-metrics["mae"])<1e-6
        if study=="current":
            snapshot=json.loads((root/"frontend/public/demo"/(ticker+".json")).read_text())
            assert snapshot["symbol"]==sym and snapshot["data"][-1]["date"]==report["end"]
            assert index[ticker]["rows"]==snapshot["data"][-25:]
            if "example" in snapshot:
                assert snapshot["example"]["metrics"]==report["metrics"]["CNN-LSTM"]
        print(study,sym,len(ledger),"OK")
