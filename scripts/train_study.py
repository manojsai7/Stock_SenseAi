"""Bounded rolling-origin comparison. Resume only matching snapshots and code."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import json,sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from ml.study import BASE,CORE,DATA,STORE,VERSION,features,digest,predict,clean

torch.set_num_threads(1)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
SEEDS=[17,42,73]
CNN='CNN-LSTM'
CANDIDATES=[BASE,'Ridge','XGBoost','LSTM',CNN,'Attention CNN-LSTM','CNN-LSTM 60','CNN-LSTM Huber','CNN-LSTM core','CNN-LSTM no index','Price CNN-LSTM']
def spec(name):
    cols=list(range(16))
    if name=='CNN-LSTM core': cols=[0,1,2,3,4,7,13]
    if name=='CNN-LSTM no index': cols=cols[:14]
    if name=='Price CNN-LSTM': cols=list(range(16,22))
    return (60 if name.endswith('60') else 30),cols


class Network(nn.Module):
    def __init__(self,name,size):
        super().__init__()
        if name!='LSTM':
            self.conv=nn.Conv1d(size,12,3,padding=1)
            size=12
        self.seq=nn.LSTM(size,12,batch_first=True)
        if name.startswith('Attention'):
            self.att=nn.Linear(12,1,bias=False)
        self.dropout=nn.Dropout(.15)
        self.head=nn.Linear(12,1)
        nn.init.zeros_(self.head.bias)

    def forward(self,x):
        if hasattr(self,'conv'):
            x=nn.functional.max_pool1d(self.conv(x.transpose(1,2)).relu(),2).transpose(1,2)
        h=self.seq(x)[0]
        v=(self.att(h).softmax(1)*h).sum(1) if hasattr(self,'att') else h[:,-1]
        return self.head(self.dropout(v)).flatten()


def fit(name,X,returns,base,n,v,out=None):
    window,cols=spec(name)
    meta=dict(name=name,window=window,columns=cols,files={})
    y=returns if name!='Price CNN-LSTM' else returns*base
    if name==BASE:
        return np.zeros(len(y)-n),meta
    a=X[:,-window:,cols]
    mean=a[:n].mean((0,1)); std=a[:n].std((0,1)).clip(1e-7)
    # All fitted quantities use training rows exclusively.
    a=((a-mean)/std).astype('float32')
    mu=y[:n].mean();sigma=max(y[:n].std(),1e-9)
    meta.update(mean=mean.tolist(),std=std.tolist(),mu=float(mu),sigma=float(sigma))
    target=((y-mu)/sigma).astype('float32')
    outputs=[]
    for seed in SEEDS[:1] if name in ('Ridge','XGBoost') else SEEDS:
        if name=='Ridge':
            m=Ridge(alpha=200).fit(a[:n,-1],target[:n])
            pred=m.predict(a[n:,-1])
            weights=dict(coef=m.coef_,bias=m.intercept_)
        elif name=='XGBoost':
            m=XGBRegressor(n_estimators=45,max_depth=2,learning_rate=.04,n_jobs=1,random_state=seed)
            m.fit(a[:n,-1],target[:n])
            pred=m.predict(a[n:,-1])
            weights=dict(ubj=np.frombuffer(m.get_booster().save_raw(raw_format='ubj'),dtype=np.uint8))
        else:
            torch.manual_seed(seed)
            model=Network(name,len(cols)).to(DEVICE)
            opt=torch.optim.Adam(model.parameters(),lr=.004)
            loss=nn.HuberLoss() if name.endswith('Huber') else nn.MSELoss()
            x=torch.as_tensor(a,device=DEVICE); t=torch.as_tensor(target,device=DEVICE)
            best=float('inf'); trace=[]
            for epoch in range(8):
                model.train()
                total=0
                for idx in torch.randperm(n,device=DEVICE).split(256):
                    opt.zero_grad()
                    err=loss(model(x[idx]),t[idx])
                    err.backward();opt.step()
                    total+=err.item()*len(idx)
                model.eval()
                with torch.no_grad():
                    val=loss(model(x[n:v]),t[n:v]).item()
                    trace.append([total/n,val])
                    if val<best:
                        best=val; selected=epoch
                        weights={k:w.detach().cpu().numpy().copy() for k,w in model.state_dict().items()}
                        pred=model(x[n:]).cpu().numpy()
                    elif epoch-selected>=2:
                        break
            meta.setdefault('curves',[]).append(trace)
        outputs.append(pred)
        if out:
            file=f'seed{seed}.npz'
            np.savez(out/file,**weights)
            meta['files'][file]=digest(out/file)
    result=np.mean(outputs,axis=0)*sigma+mu
    if name=='Price CNN-LSTM':result=result/base[n:]
    return result,meta


def metrics(a,b,p):
    error=abs(a-p); ref=abs(a-b)
    direction=np.sign(p-b); truth=np.sign(a-b)
    recalls=[float(np.mean(direction[truth==k]==k)) for k in [-1,1] if np.any(truth==k)]
    return dict(mae=error.mean(),rmse=np.sqrt(np.mean(error**2)),mape=np.mean(error/a)*100,
                direction=np.mean(direction==truth)*100,balanced=np.mean(recalls)*100,
                bias=np.mean(p-a),wins=int(sum(error<ref)),up=int(sum(direction>0)),down=int(sum(direction<0)),
                spread=float(np.std((p-b)/b)),edge=float(100*(1-error.mean()/ref.mean())))


def run(path):
    sym=path.stem;out=STORE/sym;out.mkdir(parents=True,exist_ok=True)
    index=DATA/'^NSEI.csv'
    hashes={p.name:digest(p) for p in (path,index,Path(__file__),Path('ml/study.py'),Path('ml/price.py'))}
    key=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    raw=pd.read_csv(path);stock=clean(raw)
    assert not raw.Date.duplicated().any() and stock.Close.pct_change().abs().max()<.20
    frame=features(stock,pd.read_csv(index))
    from ml.price import FEATURES
    frame[FEATURES]=stock.set_index('Date')[FEATURES]
    arr=frame[CORE+FEATURES].to_numpy()
    idx=np.array([i for i in range(59,len(frame)-1) if np.isfinite(arr[i-59:i+1]).all()])
    X=np.stack([arr[i-59:i+1] for i in idx])
    actual=frame.next.values[idx];base=frame.close.values[idx];y=actual/base-1
    dates=frame.date.values[idx]
    folds,size,val=(3,30,30) if sym=='ATHERENERG.NS' else (5,120,100)
    start=len(idx)-folds*size
    assert start-val>=100
    results=[];ledger=[]
    for f in range(folds):
        v=start+f*size;n=v-val;end=v+size
        checkpoint=Path('scratch')/key/f'{sym}-{f}.json'
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        if checkpoint.exists():
            saved=json.loads(checkpoint.read_text())
            results.append(saved['stats']);ledger+=saved['rows'];continue
        stats={};rows=[dict(date=dates[i],actual=actual[i],previous=base[i],fold=f+1) for i in range(v,end)]
        for name in CANDIDATES:
            ret,_=fit(name,X[:end],y[:end],base[:end],n,v)
            preds=base[n:end]*(1+ret)
            e=abs(actual[n:v]-preds[:val])/base[n:v]
            radius=float(np.quantile(e,.8,method='higher'))
            p=preds[val:]
            stats[name]=metrics(actual[v:end],base[v:end],p)
            for i,row in enumerate(rows):
                row[name]=p[i];row[name+'_width']=row['previous']*radius
        results.append(stats);ledger+=rows
        checkpoint.write_text(json.dumps(dict(stats=stats,rows=rows),allow_nan=False))
        print(sym,'fold',f+1,flush=True)
    scores={}
    for name in CANDIDATES:
        p=np.array([row[name] for row in ledger])
        score=metrics(actual[start:],base[start:],p)
        width=np.array([row[name+'_width'] for row in ledger])
        won=sum(r[name]['mae']<r[BASE]['mae'] for r in results)
        score.update(fold_wins=int(won),coverage=float(np.mean(abs(actual[start:]-p)<=width)*100),
                     eligible=bool(name==BASE or (won>folds/2 and score['edge']>0 and
                         min(score['up'],score['down'])>=.05*len(p) and score['spread']>.0001)))
        scores[name]=score
    winner=min((k for k in scores if scores[k]['eligible']),key=lambda k:scores[k]['mae'])
    # Freeze candidate, then train serving weights. Final tail is reserved for calibration.
    n=len(y)-val; v=n+val//2
    returns,meta=fit(winner,X,y,base,n,v,out)
    if winner!=BASE:
        estimated=predict(meta,X[-1],out)
        if winner=='Price CNN-LSTM': estimated/=base[-1]
        assert abs(estimated-returns[-1])<1e-5
    radius=float(np.quantile(abs(returns[v-n:]-y[v:]),.8,method='higher'))
    meta.update(symbol=sym,version=VERSION,hashes=hashes,config=key,train_end=dates[n-1],
                validation_end=dates[v-1],calibration_end=dates[-1],radius=radius)
    report=dict(symbol=sym,selected=winner,seeds=SEEDS,rows=len(stock),samples=len(y),
                excluded=sorted(set(raw.Date)-set(stock.Date)),unusable_windows=len(frame)-60-len(idx),
                start=stock.Date.iloc[0],end=dates[-1],test_start=dates[start],test_count=len(ledger),
                folds=results,metrics=scores,ledger=ledger,features=CORE,
                splits=[dict(train_end=dates[start+i*size-val-1],validation_end=dates[start+i*size-1],
                             test_start=dates[start+i*size],test_end=dates[start+(i+1)*size-1]) for i in range(folds)])
    (out/'report.json').write_text(json.dumps(report,allow_nan=False))
    meta['report_hash']=digest(out/'report.json')
    (out/'model.json').write_text(json.dumps(meta,allow_nan=False))
    print(sym,winner,scores[winner],flush=True)


if __name__=='__main__':
    for path in sorted(DATA.glob('*.NS.csv')):
        if len(sys.argv)==1 or path.stem in sys.argv[1:]:
            run(path)
