import React, {useState} from 'react'
import {Plot} from './Research'
import {day,money} from './market'
import {Download,Clock3,CheckCircle2,ExternalLink} from 'lucide-react'

const status={pending:'Awaiting close',awaiting_data:'Awaiting verified data',settled:'Settled'}
const result={win:'Better',tie:'Equal',loss:'Worse'}
const stamp=value=>new Date(value).toLocaleString('en-GB',{timeZone:'Asia/Kolkata',hour12:false})+' IST'
const signed=n=>(n>0?'+':n<0?'−':'')+money(Math.abs(n))
const percent=v=>Number.isFinite(v)?v.toFixed(2)+'%':'—'

export function RecordLink({forecast,book,open}){
  const row=book.data?.records.find(r=>r.target_date===forecast.target_date)
  const same=row && row.model_hash===forecast.model_hash && row.predicted_close===forecast.predicted_close && row.last_close===forecast.last_close
  const label=book.error?'Record check unavailable':!book.data?'Checking record…':!row?'Estimate not recorded':!same?'Compare with saved record':status[row.status]
  return <button className="recordLink" onClick={open}>
    {same?<CheckCircle2/>:<Clock3/>}{label} · View record
  </button>
}

function exportRows(symbol,records){
  const keys=['symbol','target_date','status','model_name','generated_at','as_of','latest_completed_session','last_close','predicted_close','actual','signed_error','absolute_error','percentage_error','direction_correct','baseline_error','result','checked_at','model_hash','pipeline_version']
  const csv=[keys.join(','),...records.map(r=>keys.map(k=>r[k]??'').join(','))].join('\r\n')
  const a=document.createElement('a')
  a.download=symbol+'-forecasts.csv'
  a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}))
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}

function Receipt({r,symbol}){
  return <section className="receipt">
    <div className="between"><h2>Forecast for {day(r.target_date)}</h2><span className="tag">{status[r.status]}</span></div>
    <div className="stats">
      <div><small>Recorded estimate</small><strong>{money(r.predicted_close)}</strong></div>
      <div><small>Previous close</small><strong>{money(r.last_close)}</strong></div>
      <div><small>Expected change</small><strong>{signed(r.expected_change)}</strong></div>
      <div><small>Actual close</small><strong>{money(r.actual)}</strong></div>
      <div><small>Absolute error</small><strong>{money(r.absolute_error)}</strong></div>
      <div><small>Direction</small><strong>{r.model_name==='Previous close'?'No call':r.status==='settled'?(r.direction_correct?'Correct':'Missed'):'—'}</strong></div>
    </div>
    {r.status==='settled'?<p>Estimate minus actual was {signed(r.signed_error)}. Absolute percentage error was {percent(r.percentage_error)}. Using the previous close would have missed by {money(r.baseline_error)}. Checked {stamp(r.checked_at)}.</p>:
      <p>{r.status==='pending'?'Scoring starts after the target session closes.':'The outcome is overdue. The feed or price basis needs checking.'} This row is excluded from performance totals.</p>}
    <div className="row"><span>Recorded before market open</span>{stamp(r.generated_at)}</div>
    <div className="row"><span>Source · {r.data_provider_source}</span>{stamp(r.as_of)}</div>
    <div className="row"><span>{r.input_count} completed sessions</span>{day(r.input_start)} – {day(r.latest_completed_session)}</div>
    <div className="row"><span>Model</span>{r.pipeline_version} · {r.model_name||'CNN-LSTM'} · {r.current_model?'Current':'Archived'}</div>
    <details><summary>Audit details and raw inputs</summary>
      <p>Training through {day(r.train_end)}. Validation through {day(r.validation_end)}. {r.calibration_end?'Range calibration through '+day(r.calibration_end)+'.':r.out_of_range?'Prices outside the training range.':'Prices within the training range.'}</p>
      <small>Model or manifest SHA-256</small><code>{r.model_hash}</code>
      <p>Each issue includes its {r.input_count} OHLCV and MA20 rows. Outcomes are appended separately. Check publication dates in the repository history.</p>
      <a href={'https://github.com/manojsai7/Stock_SenseAi/commits/master/data/price_records/'+symbol+'.jsonl'} target="_blank" rel="noreferrer">View file history <ExternalLink/></a>
      <a href={'/api/forecast/'+symbol+'/history?inputs=true'} target="_blank" rel="noreferrer">Full input data (JSON) <ExternalLink/></a>
    </details>
  </section>
}

export default function Records({book,symbol,retry}){
  const [limit,setLimit]=useState(0)
  const [chosen,choose]=useState(null)
  const {summary:s,records:rows}=book.data||{}
  const recent=rows?.filter(r=>r.status==='settled').slice(0,limit||undefined)||[]
  const current=rows?.find(r=>r.target_date===chosen)||rows?.[0]
  return <div className="research records">
    <div className="between"><h2>Forecast record</h2>{rows?.length>0&&<button className="download" onClick={()=>exportRows(symbol,rows)}><Download/> Export CSV</button>}</div>
    <small>Only forecasts saved before the target session enter this record. See Simulation for historical tests.</small>
    {book.error&&<div className="notice" role="alert">{book.error} {book.data&&'Showing the last successful check.'}<button onClick={retry}>Retry</button></div>}
    {!book.data&&book.pending&&<p>Loading forecast records…</p>}
    {s&&<section>
      <div className="between"><h2>Current model results</h2><small>{s.count} settled · {s.pending} pending · {s.awaiting_data} overdue</small></div>
      <small>First target {day(book.data.first_target)} · {book.data.missing_sessions.length} missed sessions</small>
      {book.data.missing_sessions.length>0&&<p className="caution">No pre-market record for {book.data.missing_sessions.map(day).join(', ')}. These dates are excluded, never backfilled.</p>}
      {s.count>0?<><div className="stats">{[['MAE',money(s.mae)],['Baseline MAE',money(s.baseline_mae)],['RMSE',money(s.rmse)],['MAPE',percent(s.mape)],['Direction hit rate',s.direction==null?'No call':percent(s.direction)],['Beat baseline',s.wins+' / '+s.count]].map(([k,v])=><div key={k}><small>{k}</small><strong>{v}</strong></div>)}</div>
      <p>The baseline carries forward the last close. Lower absolute error wins. {s.ties} ties. A direction hit requires an exact match of up, down or flat.</p></>:<p>No settled results yet. Accuracy will appear after the first actual close is verified.</p>}
    </section>}
    {!!recent.length&&<section><div className="between"><h2>Settled forecasts · All versions</h2><div className="segments">{[10,30,0].map(k=><button key={k} aria-pressed={limit===k} onClick={()=>setLimit(k)}>{k||'All'}</button>)}</div></div>
    <p>Last {recent.length} results · MAE {money(recent.reduce((s,r)=>s+r.absolute_error,0)/recent.length)} · Baseline {money(recent.reduce((s,r)=>s+r.baseline_error,0)/recent.length)}</p>
    <Plot data={recent.slice().reverse().map(r=>({date:r.target_date,actual:r.actual,'CNN-LSTM':r.predicted_close}))} theme={document.querySelector('.app')?.dataset.theme} label="Recorded"/></section>}
    {current&&<>
      <Receipt r={current} symbol={symbol}/>
      <section><h2>All recorded sessions</h2><p>Select a date to inspect the original forecast. Only settled rows from the current model count toward its results.</p>
      <div className="scroll"><table><thead><tr>{['Target date','Status','Forecast','Actual','Error','Direction','Vs baseline'].map(h=><th key={h}>{h}</th>)}</tr></thead>
      <tbody>{rows.map(r=><tr key={r.target_date} className={current===r?'highlight':''}><td><button onClick={()=>choose(r.target_date)}>{day(r.target_date)}</button></td><td>{status[r.status]}</td><td>{money(r.predicted_close)}</td><td>{money(r.actual)}</td><td>{money(r.absolute_error)}</td><td>{r.model_name==='Previous close'?'No call':r.status==='settled'?(r.direction_correct?'Hit':'Miss'):'—'}</td><td>{result[r.result]||'—'}</td></tr>)}</tbody></table></div></section>
    </>}
  </div>
}
