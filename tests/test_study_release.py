from datetime import datetime
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.services import selected,market_feed as feed,price_records as records
from ml.study import DATA,features,clean,BASE

client=TestClient(app)


def test_fallback_has_no_directional_score():
    row=dict(model_name=BASE,actual=102,predicted_close=100,last_close=100)
    result=records.score(row)
    assert result['result']=='tie' and result['direction_correct'] is None


@pytest.mark.parametrize('symbol',selected.prices.locks)
def test_rolling_selection_and_replay(symbol,monkeypatch):
    meta,r,checksum=selected.bundle(symbol)
    candidates=[k for k,v in r['metrics'].items() if v['eligible']]
    assert min(candidates,key=lambda k:r['metrics'][k]['mae'])==r['selected']
    assert len(r['splits'])==(3 if symbol=='ATHERENERG.NS' else 5)
    dates=[row['date'] for row in r['ledger']]
    assert dates==sorted(set(dates))
    for fold in r['splits']:
        assert fold['train_end']<fold['validation_end']<fold['test_start']<fold['test_end']
    for k,metric in r['metrics'].items():
        assert metric['mae']==pytest.approx(np.mean([abs(x[k]-x['actual']) for x in r['ledger']]))
        if k!=BASE and metric['eligible']:
            assert metric['fold_wins']>len(r['splits'])/2
            assert min(metric['up'],metric['down'])>=len(dates)*.05
    stamp=feed.market.tz.localize(datetime(2027,1,1,18))
    monkeypatch.setattr(feed.market,'get_current_time',lambda:stamp)
    stock=clean(pd.read_csv(DATA/(symbol+'.csv')))
    idx=pd.read_csv(DATA/'^NSEI.csv')
    monkeypatch.setattr(feed.price,'snapshot',lambda s:(stock,"Yahoo Finance",stamp.isoformat()))
    import httpx
    def fake(*args,**kwargs):
        return httpx.Response(200,request=httpx.Request('GET','https://example.test'),
            json={'chart':{'result':[{'timestamp':[int(pd.Timestamp(t).timestamp()) for t in idx.Date],
            'indicators':{'quote':[{'close':idx.Close.fillna(0).tolist()}]}}]}})
    monkeypatch.setattr(httpx,'get',fake)
    event=selected.estimate(symbol,True)
    records.validate_issue(event)
    assert event['model_hash']==checksum and event['interval'][0]<=event['predicted_close']<=event['interval'][1]
    if r['selected']==BASE:
        assert event['predicted_close']==event['last_close']
    issued=selected.current(symbol)
    assert issued['recorded'] and issued['model_hash']!=checksum
    assert client.get('/api/forecast/'+symbol+'/history').json()['records'][0]['current_model'] is False
    assert client.get('/api/forecast/'+symbol+'/performance').json()['simulation']==r['metrics']


def test_feature_causality():
    df=pd.read_csv(DATA/'TCS.NS.csv')
    index=pd.read_csv(DATA/'^NSEI.csv')
    a=features(df,index)
    df.loc[len(df)-1,'Volume']*=4
    index.loc[len(index)-1,'Close']*=1.2
    b=features(df,index)
    pd.testing.assert_frame_equal(a.iloc[:-1],b.iloc[:-1])
    assert a.iloc[-1]['index']!=b.iloc[-1]['index']


def test_bar_clock_and_stale_cache(monkeypatch):
    stamp=feed.market.tz.localize(datetime(2027,1,1,16,30))
    monkeypatch.setattr(feed.market,'get_current_time',lambda:stamp)
    sample=dict(meta=dict(symbol='TCS.NS',dataGranularity='5m'),
        timestamp=[int(stamp.timestamp())-n for n in (4200,3900,3600)],
        indicators={'quote':[dict(open=[4]*3,high=[6]*3,low=[3]*3,close=[5]*3,volume=[10]*3)]})
    result=feed.parse(sample,'TCS.NS')
    assert len(result['data'])==2
    assert result['data'][0]['time']==sample['timestamp'][0]
    monkeypatch.setattr(feed,'cache',{'TCS.NS':(0,result,False)})
    import httpx
    def timeout(*args,**kwargs):
        raise httpx.TimeoutException('test')
    monkeypatch.setattr(httpx,'get',timeout)
    assert feed.intraday('TCS.NS')['stale']
    assert client.get('/api/market/INFY.NS/candles').status_code==503
    assert client.get('/api/market/TCS.NS/candles?period=bad').status_code==422
