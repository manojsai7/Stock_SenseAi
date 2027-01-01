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
