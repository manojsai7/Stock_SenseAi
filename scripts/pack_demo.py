"""Build the static, explicitly dated dashboard fallback after training."""
import json
from ml.price import ROOT, DATA, clean
from backend.services import price_service as service
import pandas as pd

out = ROOT/"frontend/public/demo"
out.mkdir(parents=True,exist_ok=True)
index = {}
for symbol in service.locks:
    df = clean(pd.read_csv(DATA/f"{symbol}.csv"))
    stamp = json.loads((DATA/f"{symbol}.json").read_text())["retrieved"]
    service.snapshots[symbol]=(float("inf"),df,"Cached history",stamp)
    payload=service.dashboard(symbol)
    code=symbol.split(".")[0]
    index[code] = {"rows":payload["data"][-25:],"as_of":stamp}
    try:
        payload["example"]=service.forecast(symbol)
    except service.HTTPException:
        pass
    (out/f"{code}.json").write_text(json.dumps(payload,allow_nan=False,separators=(",",":")))
(out/"index.json").write_text(json.dumps(index,separators=(",",":")))

