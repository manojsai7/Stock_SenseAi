"""Causal features and portable inference shared by Colab, CI, and FastAPI."""
import json
import numpy as np
import pandas as pd
from ml.price import ROOT, clean, digest

DATA = ROOT/'data/study'
STORE = ROOT/'models_study'
BASE = 'Previous close'
CORE = ['r1','r5','r20','gap','range','ma5','ma10','ma20','ma50','rsi','macd','atr','volatility','volume','index','relative']
VERSION = 'selected-close-v1'


def features(stock, index):
    x = clean(stock).set_index('Date')
    close = x.Close
    prev = close.shift()
    ret = close.pct_change()
    m = index.copy()
    m['Date'] = pd.to_datetime(m.Date).dt.strftime('%Y-%m-%d')
    m = m.drop_duplicates('Date',keep='last').sort_values('Date').set_index('Date').Close
    market = m.where((m>0)&np.isfinite(m)).reindex(close.index).pct_change(fill_method=None)
    change = close.diff()
    f = pd.DataFrame(index=x.index)
    for k in [1,5,20]:
        f[f'r{k}'] = close.pct_change(k)
    f['gap'] = x.Open/prev-1
    f['range'] = (x.High-x.Low)/prev
    for k in [5,10,20,50]:
        f[f'ma{k}'] = close/close.rolling(k).mean()-1
    f['rsi'] = change.clip(lower=0).rolling(14).sum()/change.abs().rolling(14).sum().clip(lower=1e-8)
    # Fixed lookback EMA for bit-consistent training and live features.
    def ema(span):
        weights = (1-2/(span+1))**np.arange(49,-1,-1)
        return close.rolling(50).apply(lambda a:a@weights/weights.sum(),raw=True)
    f['macd'] = (ema(12)-ema(26))/close
    f['atr'] = (np.maximum(x.High,prev)-np.minimum(x.Low,prev)).rolling(14).mean()/close
    f['volatility'] = ret.rolling(20).std()
    f['volume'] = np.log(x.Volume/x.Volume.rolling(20).mean())
    f['index'] = market
    f['relative'] = ret-market
    f['close'] = close
    f['next'] = close.shift(-1)
    f['date'] = close.index.to_series().shift(-1)
    return f.replace([np.inf,-np.inf],np.nan)


def infer(weights, x, name):
    if name=='Ridge':
        return float(x[-1]@weights['coef']+weights['bias'].item())
    if name=='XGBoost':
        import xgboost as xgb
        reg=xgb.XGBRegressor(n_jobs=1)
        reg.load_model(bytearray(weights['ubj'].tobytes()))
        return float(reg.predict(x[-1:])[0])
    if 'conv.weight' in weights:
        windows=np.lib.stride_tricks.sliding_window_view(np.pad(x,((1,1),(0,0))),3,axis=0)
        x=np.maximum(0,np.einsum('tij,kij->tk',windows,weights['conv.weight'])+weights['conv.bias'])
        x=np.maximum(x[::2],x[1::2])
    h=c=np.zeros(weights['seq.weight_hh_l0'].shape[1])
    states=[]
    sigmoid=lambda z:1/(1+np.exp(-np.clip(z,-60,60)))
    for a in x:
        z=weights['seq.weight_ih_l0']@a+weights['seq.weight_hh_l0']@h+weights['seq.bias_ih_l0']+weights['seq.bias_hh_l0']
        i,f,g,o=np.split(z,4)
        c=sigmoid(f)*c+sigmoid(i)*np.tanh(g)
        h=sigmoid(o)*np.tanh(c)
        states.append(h)
    if 'att.weight' in weights:
        scores=np.array(states)@weights['att.weight'][0]
        w=np.exp(scores-scores.max())
        h=w@np.array(states)/w.sum()
    return float(weights['head.weight'][0]@h+weights['head.bias'][0])


def predict(meta, array, directory):
    if meta['name']==BASE:
        return 0.
    x=((array[-meta['window']:,meta['columns']]-meta['mean'])/meta['std']).astype('float32')
    preds=[]
    for file,checksum in meta['files'].items():
        if digest(directory/file)!=checksum:
            raise ValueError("Model checksum mismatch")
        with np.load(directory/file) as f:
            preds.append(infer(dict(f),x,meta['name']))
    return float(np.mean(preds)*meta['sigma']+meta['mu'])
