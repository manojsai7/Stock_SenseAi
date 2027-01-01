"""Prospective price forecasts. Only the offline recorder appends events."""
import json
import math
from datetime import datetime, date, time, timedelta
from statistics import mean
from fastapi import HTTPException
from backend.services import price_service as prices
from backend.services.market_status_service import market_status_service as market
from ml.price import ROOT, VERSION, WINDOW, FEATURES

DIRECTORY = ROOT / "data" / "price_records"
FIRST_TARGET = date(2027,1,4)


def instant(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Missing time zone")
    return dt.astimezone(market.tz)


def boundary(day, hour, minute=0):
    return market.tz.localize(datetime.combine(date.fromisoformat(day), time(hour, minute)))


def positive(value):
    return math.isfinite(value) and value > 0


def validate_issue(event):
    t = instant(event["generated_at"])
    source = instant(event["as_of"])
    target = event["target_date"]
    base = event["latest_completed_session"]
    inputs = event["inputs"]
    dates = [r["Date"] for r in inputs]
    from ml.study import VERSION as selected_version
    if not (event["pipeline_version"] in (VERSION,selected_version) and event["data_status"] == "UPDATED"
            and event["data_provider_source"]=="Yahoo Finance"
            and boundary(base,16) <= source <= t < boundary(target,9)
            and t-source < timedelta(minutes=5)
            and FIRST_TARGET <= date.fromisoformat(target)
            and market.is_trading_day(date.fromisoformat(base))
            and str(market.get_next_trading_day(date.fromisoformat(base))) == target
            and event["train_end"] < event["validation_end"] < target
            and len(dates)==event["input_count"] and dates==sorted(set(dates))
            and dates[-1]==base and dates[0]==event["input_start"]
            and all(positive(row[k]) for row in inputs for k in FEATURES)
            and round(inputs[-1]["Close"],2)==event["last_close"]
            and positive(event["predicted_close"]) and len(event["model_hash"])==64
            and event["input_count"] in ([WINDOW] if event["pipeline_version"]==VERSION else [30,60])):
        raise ValueError("Invalid timing, model or input history")


def path_for(symbol):
    prices.check(symbol)
    return DIRECTORY / (symbol+".jsonl")


def load(symbol):
    path = path_for(symbol)
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf8").splitlines():
        e = json.loads(line)
        target = e["target_date"]
        if e["symbol"]!=symbol or ("actual" in e and e["event"]!="settled"):
            raise ValueError("Mismatched stock")
        if e["event"]=="issued" and target not in rows:
            validate_issue(e)
            rows[target] = e
        elif e["event"]=="settled" and target in rows and "actual" not in rows[target]:
            if not (positive(e["actual"]) and e["observed_date"]==target and
                    boundary(target,16)<=instant(e["checked_at"])<=market.get_current_time()
                    and e["source"]=="Yahoo Finance"):
                raise ValueError("Invalid settlement")
            rows[target].update(actual=e["actual"],checked_at=e["checked_at"])
        else:
            raise ValueError("Duplicate or orphan forecast event")
    return rows


def append(event):
    path = path_for(event["symbol"])
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(event,allow_nan=False,separators=(",",":"))+"\n")


def record(symbol,predictor=None):
    rows = load(symbol)
    now = market.get_current_time()
    completed = market.get_latest_completed_trading_day(now)
    target = str(market.get_next_trading_day(completed))
    if now < boundary(str(completed),16):
        return []
    pending = [d for d,r in rows.items() if "actual" not in r and now>=boundary(d,16)]
    issue = target not in rows and now < boundary(target,9)
    if not pending and not issue:
        return []
    df, source, stamp = prices.snapshot(symbol)
    if source!="Yahoo Finance" or now-instant(stamp)>timedelta(minutes=5):
        raise ValueError("No fresh market feed")
    missing = []
    for day in pending:
        candle = df[df.Date==day]
        if len(candle)!=1 or instant(stamp)<boundary(day,16):
            missing.append(day)
            continue
        # A revised prior close can indicate a split. Do not mix price bases.
        base = rows[day]["latest_completed_session"]
        prev = df[df.Date==base]
        if len(prev)!=1 or abs(float(prev.Close.iloc[0])-rows[day]["last_close"])>.011:
            missing.append(day)
            continue
        actual = round(float(candle.Close.iloc[0]),2)
        if not positive(actual):
            missing.append(day)
            continue
        append(dict(event="settled",symbol=symbol,target_date=day,actual=actual,
                    observed_date=day,checked_at=stamp,source=source))
    if issue:
        event = (predictor or prices.forecast)(symbol, include_inputs=True)
        if event["target_date"]!=target or event["symbol"]!=symbol:
            raise ValueError("Session changed during processing")
        validate_issue(event)
        append(dict(event="issued",**event))
    return missing


def score(row):
    actual = row.get("actual")
    if actual is None:
        status = "awaiting_data" if market.get_current_time()>=boundary(row["target_date"],16) else "pending"
        return dict(status=status)
    prediction, base = row["predicted_close"], row["last_close"]
    diff = round(prediction-actual,2)
    err = abs(diff)
    naive = round(abs(actual-base),2)
    sign = lambda x: (x>0)-(x<0)
    return dict(status="settled",signed_error=diff,absolute_error=err,
                percentage_error=100*err/actual,baseline_error=naive,
                direction_correct=None if row.get('model_name')=='Previous close' else sign(prediction-base)==sign(actual-base),
                result="win" if err<naive else "tie" if err==naive else "loss")


def missing_sessions(rows):
    now = market.get_current_time()
    day = FIRST_TARGET
    missing = []
    while day <= now.date() and day.year <= 2027:
        if market.is_trading_day(day) and now>=boundary(str(day),9) and str(day) not in rows:
            missing.append(str(day))
        day += timedelta(days=1)
    return missing


def history(symbol, inputs=False, active=None):
    try:
        rows = load(symbol)
    except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
        raise HTTPException(503,"Forecast records failed validation.") from exc
    current = active or (prices.report(symbol)["model_hash"] if prices.ready(symbol) else None)
    records = []
    for day in sorted(rows,reverse=True):
        r = rows[day]
        r.update(score(r))
        r["current_model"] = r["model_hash"]==current
        if not inputs:
            r.pop("inputs")
        records.append(r)
    settled = [r for r in records if r["status"]=="settled" and r["current_model"]]
    summary = dict(count=len(settled), pending=sum(r["status"]=="pending" for r in records),
                   awaiting_data=sum(r["status"]=="awaiting_data" for r in records))
    if settled:
        summary.update(mae=mean(r["absolute_error"] for r in settled),
                       baseline_mae=mean(r["baseline_error"] for r in settled),
                       rmse=math.sqrt(mean(r["signed_error"]**2 for r in settled)),
                       mape=mean(r["percentage_error"] for r in settled),
                       direction=None if settled[0]['direction_correct'] is None else 100*mean(r["direction_correct"] for r in settled),
                       wins=sum(r["result"]=="win" for r in settled),
                       ties=sum(r["result"]=="tie" for r in settled))
    return dict(symbol=symbol,scope="prospective",model_hash=current,summary=summary,records=records,
                first_target=str(FIRST_TARGET),missing_sessions=missing_sessions(rows))
