// Reproducible exchange-local, split-adjusted OHLC; dividends are not reinvested.
import {mkdirSync, writeFileSync} from 'node:fs'
const dir='data/study'
mkdirSync(dir,{recursive:true})
for(const ticker of ['TCS','RELIANCE','INFY','ICICIBANK','HDFCBANK','ATHERENERG','^NSEI']){
 const symbol=ticker==='^NSEI'?'^NSEI':ticker+'.NS'
 const end=1798828200
 const url='https://query1.finance.yahoo.com/v8/finance/chart/'+symbol+'?interval=1d&period1=1420050600&period2='+end+'&events=div,splits'
 const r=await fetch(url,{signal:AbortSignal.timeout(25000)})
 if(!r.ok) throw Error(symbol+' '+r.status)
 const {timestamp,indicators,events}= (await r.json()).chart.result[0]
 const q=indicators.quote[0]
 const rows=timestamp.map((t,i)=>[new Date((t+19800)*1000).toISOString().slice(0,10),...['open','high','low','close','volume'].map(k=>q[k][i])])
 console.log(symbol,rows.length,rows.at(-1),Object.keys(events?.splits||{}).length)
 writeFileSync(dir+'/'+symbol+'.csv',['Date,Open,High,Low,Close,Volume',...rows.map(r=>r.join(','))].join('\n')+'\n')
 writeFileSync(dir+'/'+symbol+'.json',JSON.stringify({url,splits:events?.splits||{},retrieved:new Date().toISOString()},null,2))
}
