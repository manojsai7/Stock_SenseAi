"""One chosen estimator per stock. Never replace an issued price for its target."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
from fastapi import HTTPException
from backend.services import price_service as prices, price_records as records
from ml.price import FEATURES
from ml.study import CORE,BASE,VERSION,STORE,features,predict,digest

market=prices.market


@lru_cache(maxsize=6)
def bundle(symbol):
    prices.check(symbol)
    folder=STORE/symbol
    try:
        manifest=folder/'model.json'
        meta=json.loads(manifest.read_text())
        report=json.loads((folder/'report.json').read_text())
        if not (meta['version']==VERSION and meta['symbol']==report['symbol']==symbol and
                meta['name']==report['selected'] and digest(folder/'report.json')==meta['report_hash']
                and all(digest(folder/p)==h for p,h in meta['files'].items())):
            raise ValueError('Manifest mismatch')
        return meta,report,digest(manifest)
    except (KeyError,ValueError,OSError) as exc:
        raise HTTPException(503,'Selected model unavailable or corrupt.') from exc


def estimate(symbol,include_inputs=False):
    meta,report,checksum=bundle(symbol)
    completed=market.get_latest_completed_trading_day()
    target=market.get_next_trading_day(completed)
    if target.year>2027 or str(target)<=meta['calibration_end']:
        raise HTTPException(503,'Outside the validated forecasting dates.')
    frame,src,stamp=prices.snapshot(symbol)
    stock=frame[frame.Date<=str(completed)].dropna().tail(130)
    if len(stock)<110 or stock.Date.iloc[-1]!=str(completed) or stock.Close.pct_change().abs().max()>.2:
        raise HTTPException(503,'Waiting for validated completed prices.')
    name=meta['name']
    base=float(stock.Close.iloc[-1])
    delta=0.
    inputs=stock.tail(30)[['Date',*FEATURES]].to_dict('records')
    if name!=BASE:
        use_index=14 in meta['columns']
        if use_index:
            import httpx
            try:
                response=httpx.get('https://query1.finance.yahoo.com/v8/finance/chart/%5ENSEI',
                        params={'interval':'1d','range':'1y'},headers={'User-Agent':'Mozilla/5.0'},timeout=6)
                response.raise_for_status()
                result=response.json()['chart']['result'][0]
                index=pd.DataFrame(dict(Date=pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(market.tz),
                                        Close=result['indicators']['quote'][0]['close']))
            except (httpx.HTTPError,ValueError,IndexError,TypeError,KeyError) as exc:
                raise HTTPException(503,'Nifty data unavailable for the selected model.') from exc
        else:
            index=stock
        feat=features(stock,index)
        feat[FEATURES]=stock.set_index('Date')[FEATURES]
        array=feat[CORE+FEATURES].tail(meta['window']).to_numpy()
        if not np.isfinite(array[:,meta['columns']]).all():
            raise HTTPException(503,'Incomplete feature history.')
        inputs=stock.tail(meta['window'])[['Date',*FEATURES]].to_dict('records')
        for r,values in zip(inputs,array):
            r['model_features']=values[meta['columns']].tolist()
        delta=predict(meta,array,STORE/symbol)
        if name=='Price CNN-LSTM':
            delta/=base
    if not np.isfinite(delta) or abs(delta)>.2:
        raise HTTPException(503,'Estimate withheld for review.')
    value=round(base*(1+delta),2)
    move=round(value-round(base,2),2)
    width=base*meta['radius']
    result=dict(symbol=symbol,pipeline_version=VERSION,model_hash=checksum,model_name=name,
        generated_at=market.get_current_time().isoformat(),latest_completed_session=str(completed),
        target_date=str(target),last_close=round(base,2),predicted_close=value,expected_change=move,
        expected_change_pct=round(move/base*100,2),direction='UP' if move>0 else 'DOWN' if move<0 else 'FLAT',
        train_end=meta['train_end'],validation_end=meta['validation_end'],calibration_end=meta['calibration_end'],
        interval=[round(value-width,2),round(value+width,2)],metrics=report['metrics'][name],
        baseline_mae=report['metrics'][BASE]['mae'],test_count=report['test_count'],
        input_count=len(inputs),input_start=inputs[0]['Date'],as_of=stamp,data_provider_source=src,
        data_status='UPDATED' if src=='Yahoo Finance' else 'CACHED')
    if include_inputs:
        result['inputs']=inputs
    return result


def current(symbol):
    target=str(market.get_next_trading_day(market.get_latest_completed_trading_day()))
    issued=records.load(symbol).get(target)
    if issued:
        return dict({k:v for k,v in issued.items() if k!='inputs'},recorded=True)
    return dict(estimate(symbol),recorded=False)


def history(symbol,inputs=False):
    return records.history(symbol,inputs,active=bundle(symbol)[2])


def research(symbol):
    meta,report,h=bundle(symbol)
    return dict(report,model_hash=h,calibration_end=meta['calibration_end'])
