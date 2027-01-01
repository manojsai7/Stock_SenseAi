"""Shared, bounded cache for intraday bars. Daily inference never consumes this feed."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Lock
import time
import httpx
import pandas as pd
from fastapi import HTTPException
from backend.services import price_service as price

market=price.market
cache={}
locks={s:Lock() for s in price.locks}
pool=ThreadPoolExecutor(max_workers=3)


def parse(result,symbol):
    meta=result['meta']
    if meta['symbol']!=symbol or meta['dataGranularity']!='5m':
        raise ValueError('Unexpected series')
    frame=pd.DataFrame(result['indicators']['quote'][0])
    frame.index=pd.to_datetime(result['timestamp'],unit='s',utc=True).tz_convert(market.tz)
    frame=frame.loc[~frame.index.duplicated(keep='last')].sort_index()
    # Provider sometimes appends a single 15:30 closing quote.
    frame=frame.between_time('09:15','15:30',inclusive='left').dropna()
    frame=frame[(frame.low>0)&(frame.low<=frame[['open','close']].min(axis=1))&
                (frame.high>=frame[['open','close']].max(axis=1))&(frame.volume>=0)]
    frame=frame[frame.index<=market.get_current_time()]
    if len(frame)<2:
        raise ValueError('No intraday history')
    frame['ma20']=frame.close.rolling(20).mean()
    frame['date']=frame.index.strftime('%Y-%m-%d')
    frame['time']=frame.index.as_unit('ns').astype('int64')//10**9
    import json
    rows=json.loads(frame.round(2).to_json(orient='records'))
    return dict(symbol=symbol,data=rows,observed_at=frame.index[-1].isoformat(),
                retrieved_at=market.get_current_time().isoformat(),interval='5m',
                source='Yahoo Finance',delay_minutes=meta.get('exchangeDataDelayedBy'))


def intraday(symbol):
    price.check(symbol)
    with locks[symbol]:
        now=time.monotonic()
        expiry,last,failed=cache.get(symbol,(0,None,False))
        session=market.get_market_status()
        if now>=expiry:
            try:
                r=httpx.get('https://query1.finance.yahoo.com/v8/finance/chart/'+symbol,
                            params=dict(range='5d',interval='5m'),timeout=4,headers={'User-Agent':'Mozilla/5.0'})
                r.raise_for_status()
                fresh=parse(r.json()['chart']['result'][0],symbol)
                if last and fresh['observed_at']<last['observed_at']:
                    raise ValueError('Feed went backwards')
                last,failed=fresh,False
            except (httpx.HTTPError,KeyError,ValueError,IndexError,TypeError) as e:
                price.log.warning("intraday %s %s",symbol,e)
                failed=True
            cache[symbol]=(now+50,last,failed)
        if not last:
            raise HTTPException(503,'Intraday data unavailable. Daily history is available separately.')
        seen=datetime.fromisoformat(last['observed_at'])
        stale=failed or (market.get_current_time()-seen>timedelta(minutes=15) if session=='OPEN'
                         else seen.date()<market.get_latest_completed_trading_day())
        return dict(last,stale=stale,market_status=session)


def quote(symbol):
    try:
        d=price.dashboard(symbol)
        return dict(symbol=symbol,rows=d['data'][-25:],stale=d['stale'],retrieved_at=d['as_of'])
    except Exception:
        price.log.exception('Watchlist %s unavailable',symbol)
        return dict(symbol=symbol,rows=[],stale=True)


def overview():
    return dict(market_status=market.get_market_status(),quotes=list(pool.map(quote,price.locks)))


def candles(symbol,period):
    if period in ('1D','1W'):
        data=intraday(symbol)
        if period=='1D':
            data['data']=[r for r in data['data'] if r['date']==data['data'][-1]['date']]
        return data
    d=price.dashboard(symbol)
    last=pd.Timestamp(d['data'][-1]['date'])
    start=last-pd.DateOffset(months={'1M':1,'3M':3,'6M':6,'1Y':12,'5Y':60}[period])
    return dict(d,data=[r for r in d['data'] if r['date']>=str(start.date())],
                interval='1d',observed_at=str(last.date()),retrieved_at=d['as_of'])
