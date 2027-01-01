"""One bounded market request per symbol shared by chart and price inference."""
import json
import logging
import time
from functools import lru_cache
from threading import Lock
import httpx
import numpy as np
import pandas as pd
from fastapi import HTTPException
from backend.core.config import settings
from backend.services.market_status_service import market_status_service as market
from ml.price import ART, DATA, FEATURES, WINDOW, VERSION, clean, digest, prices, scale

log = logging.getLogger(__name__)
locks = {s: Lock() for s in settings.SUPPORTED_STOCKS}
snapshots = {}
model_lock = Lock()


def check(symbol):
    if symbol not in locks:
        raise HTTPException(404, "Select a supported NSE stock.")


@lru_cache(maxsize=12)
def report(symbol, study="current"):
    check(symbol)
    path = ART / study / symbol
    try:
        meta = json.loads((path/"report.json").read_text())
        if (meta["symbol"] != symbol or meta["features"] != FEATURES or
                meta["window"] != WINDOW or meta["pipeline_version"] != VERSION or
                meta["model_hash"] != digest(path/"model.keras") or
                meta["data_hash"] != digest(DATA/f"{symbol}.csv") or
                len(meta["min"]) != 6 or len(meta["range"]) != 6 or
                min(meta["range"]) <= 0):
            raise ValueError("Invalid model manifest")
        return meta
    except (OSError, ValueError, KeyError) as exc:
        log.warning("Artifact check %s: %s", symbol, exc)
        raise HTTPException(503, "Model files unavailable or inconsistent.") from exc


def ready(symbol):
    try:
        report(symbol)
        return True
    except HTTPException:
        return False


@lru_cache(maxsize=6)
def network(symbol):
    from tensorflow import keras
    model = keras.models.load_model(ART/"current"/symbol/"model.keras", compile=False)
    if tuple(model.input_shape[1:]) != (WINDOW, 6):
        raise ValueError("Invalid network shape")
    return model


def fetch(symbol):
    r = httpx.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                  params={"range":"10y","interval":"1d"}, headers={"User-Agent":"Mozilla/5.0"},
                  timeout=6)
    r.raise_for_status()
    result = r.json()["chart"]["result"][0]
    if result["meta"]["symbol"] != symbol:
        raise ValueError("Unexpected symbol")
    frame = pd.DataFrame(result["indicators"]["quote"][0]).rename(columns=str.title)
    frame["Date"] = pd.to_datetime(result["timestamp"],unit="s",utc=True).tz_convert("Asia/Kolkata")
    return clean(frame)


def snapshot(symbol):
    check(symbol)
    with locks[symbol]:
        now = time.monotonic()
        prior = snapshots.get(symbol)
        if prior and now < prior[0]:
            return prior[1:]
        try:
            df = fetch(symbol)
            if len(df) < 50 or (prior and df.Date.iloc[-1] < prior[1].Date.iloc[-1]):
                raise ValueError("Incomplete series")
            source = "Yahoo Finance"
        except Exception as exc:
            log.warning("Price provider %s: %s", symbol, exc)
            try:
                df = prior[1] if prior else clean(pd.read_csv(DATA/f"{symbol}.csv"))
            except OSError as err:
                raise HTTPException(503, "No price history available.") from err
            source = "Cached history"
        stamp = market.get_current_time().isoformat() if source == "Yahoo Finance" else (
            prior[3] if prior else json.loads((DATA/f"{symbol}.json").read_text())["retrieved"])
        snapshots[symbol] = (now+45, df, source, stamp)
        return df, source, stamp


def dashboard(symbol):
    df, source, stamp = snapshot(symbol)
    d = df.tail(1250).round(2)
    last, prev = d.iloc[-1], d.iloc[-2].Close
    return dict(symbol=symbol, market_status=market.get_market_status(), source=source,
                as_of=stamp, stale=source!="Yahoo Finance" or last.Date < str(market.get_latest_completed_trading_day()),
                previous_close=float(prev), change_pct=round((last.Close/prev-1)*100,2),
                sections={"history":"available","forecast":"available" if ready(symbol) else "unavailable"},
                data=json.loads(d.rename(columns=str.lower).to_json(orient="records")))


def forecast(symbol, *, include_inputs=False):
    meta = report(symbol)
    df, source, stamp = snapshot(symbol)
    completed = market.get_latest_completed_trading_day()
    frame = df[df.Date <= str(completed)].dropna().tail(WINDOW)
    if len(frame)!=WINDOW or frame.Date.iloc[-1]!=str(completed):
        raise HTTPException(503, "Waiting for the latest completed NSE session.")
    if frame.Close.pct_change().abs().max() > .20:
        raise HTTPException(503, "Price discontinuity requires review.")
    x = scale(frame[FEATURES].to_numpy(), meta)[None]
    try:
        with model_lock:
            output = network(symbol)(x,training=False)
        price = float(prices(output,meta)[0])
    except Exception as exc:
        log.exception("Price inference failed for %s", symbol)
        raise HTTPException(503, "Prediction engine unavailable.") from exc
    last = float(frame.Close.iloc[-1])
    if not np.isfinite(price) or price<=0 or abs(price/last-1)>.20:
        raise HTTPException(503, "Abnormal prediction withheld for review.")
    target = market.get_next_trading_day(completed)
    if target.year > 2027:
        raise HTTPException(503, "Trading calendar needs updating.")
    delta = round(price,2)-round(last,2)
    return dict(symbol=symbol, pipeline_version=VERSION, latest_completed_session=str(completed),
                generated_at=market.get_current_time().isoformat(), model_hash=meta["model_hash"],
                train_end=meta["train_end"], validation_end=meta["validation_end"],
                input_start=frame.Date.iloc[0], input_count=WINDOW,
                **({"inputs":frame[["Date", *FEATURES]].to_dict("records")} if include_inputs else {}),
                last_close=round(last,2), predicted_close=round(price,2), target_date=str(target),
                expected_change=round(delta,2), expected_change_pct=round(100*delta/last,2),
                direction="UP" if delta>0 else "DOWN" if delta<0 else "FLAT",
                data_status="CACHED" if source!="Yahoo Finance" else "UPDATED",
                data_provider_source=source, as_of=stamp, metrics=meta["metrics"]["CNN-LSTM"],
                baseline_mae=meta["metrics"]["Previous close"]["mae"], test_count=meta["split"][2],
                out_of_range=bool((x[:,:,:4]>1).any() or (x[:,:,:4]<0).any()))
