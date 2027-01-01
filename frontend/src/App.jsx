import React,{lazy,Suspense,useEffect,useState} from 'react'
import {Activity,ArrowUp,ArrowDown,Star,Search,Sun,Moon,RefreshCw,ArrowUpRight,Layers,ChartNoAxesCombined,BookOpen,History,SlidersHorizontal,X} from 'lucide-react'
import {names,version,stored,save,day,money,pct,tone,useResource} from './market'
import PriceChart from './PriceChart'
import Records,{RecordLink} from './Records'
import {ClipboardCheck} from 'lucide-react'
const Research=lazy(()=>import('./Research'))
const codes=Object.keys(names)
const tabs=[['Market',ChartNoAxesCombined],['History',History],['Research',BookOpen]]

function Spark({rows}) {
  const v=rows.map(r=>r.close),lo=Math.min(...v),span=Math.max(...v)-lo||1
  return <svg className={'spark '+tone(v.at(-1)-v[0])} viewBox="0 0 72 32" aria-hidden>
    <polyline points={v.map((x,i)=>[i*72/(v.length-1),29-(x-lo)*26/span].join(',')).join(' ')} stroke="currentColor" strokeWidth="1.7" fill="none" strokeLinejoin="round"/>
  </svg>
}
function Watchlist({code,select,watch,update,quotes}) {
  const [edit,setEdit]=useState(false)
  function move(s,i){
    const copy=watch.filter(k=>k!==s)
    copy.splice(i,0,s);update(copy)
  }
  return <aside>
    <div className="between"><h2>Watchlist</h2><button className="icon" aria-label="Edit watchlist" aria-pressed={edit} onClick={()=>setEdit(!edit)}>{edit?<X/>:<SlidersHorizontal/>}</button></div>
    <div className="list">{watch.map((s,i)=>{
      const rows=quotes[s]?.rows, last=rows?.at(-1),prev=rows?.at(-2)
      const change=prev?(last.close/prev.close-1)*100:0
      return <div className={'watch '+(s===code?'selected':'')} key={s}>
        <button onClick={()=>select(s)} title={last?day(last.date):s}>
          <span><strong>{s}</strong><small>{last?(quotes[s]?.stale||!quotes[s]?.retrieved_at?'Saved ':'')+day(last.date).slice(0,6):'NSE'}</small></span>
          {!edit && last && <><Spark rows={rows}/><span className="right">{last.close.toFixed(2)}<small className={tone(change)}>{pct(change)}</small></span></>}
        </button>
        {edit && <><button aria-label={'Move '+s+' up'} disabled={!i} onClick={()=>move(s,i-1)}><ArrowUp/></button><button aria-label={'Move '+s+' down'} disabled={i===watch.length-1} onClick={()=>move(s,i+1)}><ArrowDown/></button><button aria-label={'Remove '+s} onClick={()=>update(watch.filter(k=>k!==s))}><X/></button></>}
      </div>
    })}</div>
    {watch.length<codes.length && <div className="add">{codes.filter(s=>!watch.includes(s)).map(s=><button key={s} onClick={()=>update([...watch,s])}>+ {s}</button>)}</div>}
    <small className="asideNote">Daily bars · Refresh every minute<br/>Watchlist saved on this device</small>
  </aside>
}
function Forecast({state,example,open,retry,book,inspect}) {
  const f=state.data||example
  const archived=!state.data||state.error||f?.data_status==='CACHED'
  const expired=f && Date.now()>=Date.parse(f.target_date+'T15:30:00+05:30')
  return <section className="forecast">
    <div className="between"><h2>{expired?'Past estimate':'Next close'}</h2><span className="tag">{f?.model_name||'CNN-LSTM'}</span></div>
    {state.pending && <p role="status">{state.waking?'Backend starting · retrying…':'Updating forecast…'}</p>}
    {state.error && <p role="alert">{state.error} <button onClick={retry}>Retry</button></p>}
    {f && <>
      <small>{archived?'Saved estimate · ':''}{day(f.target_date)}</small>
      {archived&&<small>Data as of {day(f.latest_completed_session)}</small>}
      <div className="number">{money(f.predicted_close)}</div>
      <strong className={tone(f.expected_change)}>{f.expected_change>0?'+':f.expected_change<0?'−':''}{money(Math.abs(f.expected_change))} ({pct(f.expected_change_pct)})</strong>
      <div className="row"><span>{day(f.latest_completed_session)} close</span>{money(f.last_close)}</div>
      {f.model_name==='Previous close'&&<p>Baseline fallback · No trained model qualified. No directional call.</p>}
      {f.interval&&<p>80% historical range<br/><strong>{money(f.interval[0])} – {money(f.interval[1])}</strong><br/>Rolling coverage {f.metrics.coverage.toFixed(1)}%. Future coverage may differ.</p>}
      {f.recorded&&!f.model_name&&<p>Issued before the upgrade. The rolling simulation evaluates the new selection.</p>}
      <RecordLink forecast={f} book={book} open={inspect}/>
      <div className="row"><span>Backtest MAE</span>{money(f.metrics.mae)}</div>
      <div className="row"><span>Backtest baseline MAE</span>{money(f.baseline_mae)}</div>
      <p>{f.test_count} historical tests · {f.recorded?'Original recorded estimate':'Estimate only'}</p>
      {Math.abs(f.expected_change)<f.metrics.mae && <p className="caution">The estimated move is smaller than the model’s average error.</p>}
      {f.out_of_range && <p className="caution">Recent prices extend beyond the training range.</p>}
      <button className="action" onClick={open}>Inspect rolling simulation <ArrowUpRight/></button>
    </>}
  </section>
}
export default function App(){
  const initial=stored('ticker','RELIANCE')
  const [code,setCode]=useState(codes.includes(initial)?initial:'RELIANCE')
  const [theme,setTheme]=useState(stored('theme','dark'))
  const [watch,setWatch]=useState(()=>{const w=stored('watch',codes);return Array.isArray(w)?[...new Set(w.filter(s=>codes.includes(s)))]:codes})
  const [tab,setTab]=useState('Market'),[query,setQuery]=useState(''),[search,setSearch]=useState(false)
  const [mode,setMode]=useState('Recorded')
  const [revision,refresh]=useState(0),[demo,setDemo]=useState(null),[quotes,setQuotes]=useState({})
  const symbol=code+'.NS'
  const chart=useResource('/dashboard/'+symbol,revision,true)
  const prediction=useResource('/forecast/'+symbol,revision,true)
  const book=useResource('/forecast/'+symbol+'/history',revision,true)
  const overview=useResource('/market/overview',revision,true)
  useEffect(()=>{if(overview.data)setQuotes(old=>({...old,...Object.fromEntries(overview.data.quotes.filter(q=>q.rows.length).map(q=>[q.symbol.split('.')[0],q]))}))},[overview.data])
  const retry=()=>refresh(x=>x+1)
  useEffect(()=>{save('ticker',code);save('watch',watch);save('theme',theme)},[code,watch,theme])
  useEffect(()=>{fetch('/demo/index.json').then(r=>r.json()).then(x=>setQuotes(q=>({...x,...q}))).catch(()=>{})},[])
  useEffect(()=>{
    const a=new AbortController()
    fetch('/demo/'+code+'.json',{signal:a.signal}).then(r=>r.json()).then(setDemo).catch(()=>{})
    return ()=>a.abort()
  },[code])
  useEffect(()=>{if(chart.data?.symbol===symbol)setQuotes(q=>({...q,[code]:{rows:chart.data.data.slice(-25),stale:chart.data.stale,retrieved_at:chart.data.as_of}}))},[chart.data,symbol])
  const history=chart.data||(demo?.symbol===symbol?demo:null)
  const last=history?.data.at(-1)
  function select(s){setCode(s);setQuery('');setSearch(false)}
  const matches=codes.filter(s=>(s+' '+names[s]).toLowerCase().includes(query.trim().toLowerCase()))
  return <div className="app" data-theme={theme}>
    <header><div className="top">
      <div className="brand"><Activity/>StockSense <b>AI</b></div>
      <nav>{tabs.map(([t,Icon])=><button key={t} aria-pressed={tab===t} onClick={()=>{setTab(t);setMode('Recorded')}}><Icon/>{t}</button>)}</nav>
      <div className="search" onBlur={e=>{if(!e.currentTarget.contains(e.relatedTarget))setSearch(false)}}>
        <Search/><input aria-label="Search stocks" placeholder="Search NSE stocks" value={query} onChange={e=>setQuery(e.target.value)} onFocus={()=>setSearch(true)} onKeyDown={e=>{if(e.key==='Escape')setSearch(false);if(e.key==='Enter'&&matches.length)select(matches[0])}}/>
        {search && <div className="results">{matches.map(s=><button key={s} onClick={()=>select(s)}>{s}<small>{names[s]}</small></button>)}{!matches.length&&'No matching stock'}</div>}
      </div>
      <button className="icon" aria-label="Toggle theme" onClick={()=>setTheme(theme==='dark'?'light':'dark')}>{theme==='dark'?<Sun/>:<Moon/>}</button>
    </div></header>
    <div className="layout">
      <Watchlist {...{code,select,watch,quotes}} update={setWatch}/>
      <main>
        <div className="between headline">
          <div><div className="eyebrow">NSE &nbsp; / &nbsp; {code} &nbsp; · &nbsp; INR</div>
          <h1>{names[code]} <button aria-label="Toggle favorite" aria-pressed={watch.includes(code)} onClick={()=>setWatch(watch.includes(code)?watch.filter(k=>k!==code):[...watch,code])}><Star/></button></h1></div>
          <div className="status"><span>{chart.data&&!chart.error?'Market '+history.market_status.toLowerCase().replace('_',' '):history?'Saved data':'Connecting'}</span><button className="icon" aria-label="Refresh data" onClick={retry}><RefreshCw/></button></div>
        </div>
        {(chart.error||chart.waking||history?.stale||!chart.data)&&<div className="notice" role="status">{chart.error||(chart.waking?'Backend starting · retrying…':chart.pending?'Updating market data…':'Source delayed.')} {last&&'Showing saved prices through '+day(last.date)+'.'} <button onClick={retry}>Retry</button></div>}
        {tab==='History'&&<div className="tools"><div className="segments">{['Recorded','Simulation','Daily closes'].map(v=><button key={v} aria-pressed={mode===v} onClick={()=>setMode(v)}>{v}</button>)}</div></div>}
        {tab==='History'&&mode==='Recorded'?<Records key={symbol} {...{book,symbol,retry}}/>:tab==='Market'?<>
          <div className="workspace">
            <section className="chart">
              {last?<><div className="quote"><span className="number">{money(last.close)}</span><strong className={tone(history.change_pct)}>{pct(history.change_pct)}</strong><small>1 day · May be delayed</small></div>
              <small>{day(last.date)} · {history.source}</small>
              <PriceChart key={code} rows={history.data} theme={theme} symbol={symbol} revision={revision}/></>:<p>Price history {chart.pending?'loading…':'unavailable'}</p>}
            </section>
            <Forecast state={prediction} example={demo?.symbol===symbol?demo.example:null} open={()=>{setTab('History');setMode('Simulation')}} retry={retry} book={book} inspect={()=>{setTab('History');setMode('Recorded')}}/>
          </div>
          {last&&<section className="stats">{[['Open',money(last.open)],['High',money(last.high)],['Low',money(last.low)],['Previous close',money(history.previous_close)],['Volume',last.volume.toLocaleString('en-IN')],['20-day mean',money(last.ma20)]].map(([k,v])=><div key={k}><small>{k}</small><strong>{v}</strong></div>)}</section>}
        </>:<Suspense fallback={<p>Opening analysis…</p>}><Research key={symbol} {...{symbol,tab,theme,revision,retry,history,mode}}/></Suspense>}
        <footer>Educational forecasts · Prices may be delayed · No trading advice {history&&<> · Data retrieved {new Date(history.as_of).toLocaleString('en-GB',{timeZone:'Asia/Kolkata'})} IST</>}</footer>
      </main>
    </div>
  </div>
}
