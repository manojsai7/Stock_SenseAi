import React,{useEffect,useRef,useState} from 'react'
import {money,day,useResource,version} from './market'

export function Plot({data,theme,loss=false,label='CNN-LSTM'}){
  const ref=useRef()
  const [failed,setFailed]=useState(false)
  useEffect(()=>{
    const el=ref.current
    let disposed=false, plot, observer
    import('plotly.js-cartesian-dist-min').then(async ({default:P})=>{
      if(disposed)return
      plot=P
      const style=getComputedStyle(el)
      const color=k=>style.getPropertyValue('--'+k).trim()
      const traces=(loss?['Train','Validation']:['Actual','CNN-LSTM']).map((name,i)=>({
        name:i&&!loss?label:name,x:data.map((v,j)=>loss?j+1:v.date),y:data.map(v=>loss?v[i]:v[i?'CNN-LSTM':'actual']),
        type:'scatter',mode:data.length<10?'lines+markers':'lines',line:{color:color(i?'gold':'green'),width:2,dash:i?'dot':'solid'}
      }))
      const axis={gridcolor:color('line'),automargin:true}
      await P.newPlot(el,traces,{paper_bgcolor:'transparent',plot_bgcolor:'transparent',font:{color:color('soft')},
        margin:{l:55,t:10,r:15,b:40},legend:{orientation:'h'},hovermode:'x unified',
        xaxis:{...axis,title:{text:loss?'Epoch':'Trading session'}},yaxis:{...axis,title:{text:loss?'Scaled MSE':'Close (₹)'}}},
        {displayModeBar:false,scrollZoom:false,responsive:true})
      if(disposed)return
      observer=new ResizeObserver(()=>P.Plots.resize(el))
      observer.observe(el)
    }).catch(()=>setFailed(true))
    return ()=>{disposed=true;observer?.disconnect();if(plot)plot.purge(el)}
  },[data,theme,loss,label])
  return <div className="plot" ref={ref}>{failed?'Chart unavailable. Use the downloaded report.':''}</div>
}

function BacktestRows({report,label='CNN-LSTM'}){
  const [filter,setFilter]=useState('All')
  const rows=report.ledger.map(r=>{
    const predicted=r['CNN-LSTM'], baseline=r['Previous close']
    const error=Math.abs(predicted-r.actual), naive=Math.abs(baseline-r.actual)
    return {...r,predicted,baseline,error,naive,hit:Math.sign(predicted-baseline)===Math.sign(r.actual-baseline)}
  })
  const shown=rows.filter(r=>filter==='All'||(filter==='Wrong direction'?!r.hit:r.error>r.naive))
  const model=report.metrics['CNN-LSTM']
  return <section>
    <h2>Prediction history</h2>
    {label==='Previous close'?<p>The fallback repeats the prior close. It makes no directional call.</p>:<p>Over {rows.length} test sessions the direction matched on {rows.filter(r=>r.hit).length} days ({model.direction.toFixed(1)}%). The model beat the previous close on absolute error on {rows.filter(r=>r.error<r.naive).length} days.</p>}
    <div className="tools"><div className="segments">{(label==='Previous close'?['All']:['All','Wrong direction','Worse than baseline']).map(k=><button key={k} onClick={()=>setFilter(k)} aria-pressed={filter===k}>{k}</button>)}</div><small>{shown.length} sessions</small></div>
    <div className="scroll"><table><thead><tr>{['Session','Actual',label,'Absolute error','Direction','Previous close','Baseline error'].map(k=><th key={k}>{k}</th>)}</tr></thead>
      <tbody>{shown.reverse().map(r=><tr key={r.date}><td>{day(r.date)}</td><td>{money(r.actual)}</td><td>{money(r.predicted)}</td><td>{money(r.error)}</td><td className={label==='Previous close'?'':r.hit?'positive':'negative'}>{label==='Previous close'?'No call':r.hit?'Hit':'Miss'}</td><td>{money(r.baseline)}</td><td>{money(r.naive)}</td></tr>)}</tbody>
    </table></div>
    <small>Scores use unrounded values. A flat forecast only matches an unchanged close.</small>
  </section>
}

function Archive({symbol,revision}){
  const v=useResource('/predictions/'+symbol+'/multi-model',revision)
  const gru=useResource(symbol==='RELIANCE.NS'?'/research/challenger-prediction/'+symbol:null,revision)
  return <section><h2>Earlier experiments</h2>
    <p>These models predict returns. They use different dates and training procedures, so their forecasts are shown separately.</p>
    {v.pending?'Loading comparison…':v.data?.supported?<><div className="row"><span>V1 · Stationary CNN-LSTM · {day(v.data.target_date)}</span>{money(v.data.v1_next_forecast?.predicted_close)}</div>
      <div className="row"><span>V3 · Attention ensemble · {day(v.data.target_date)}</span>{money(v.data.v3_next_forecast?.predicted_close)}</div></>:'V1 and V3 unavailable for this session.'}
    {symbol==='RELIANCE.NS' && <div className="row"><span>V2 · Experimental GRU · {day(gru.data?.target_trading_date)}</span>{gru.pending?'Loading…':money(gru.data?.predicted_next_session_close)}</div>}
  </section>
}
function ArchiveStudy({symbol,tab,theme,revision,retry}){
  const [study,setStudy]=useState('current')
  const state=useResource('/models/'+symbol+'/metrics?pipeline_version='+version+'&study='+study,revision)
  const [saved,setSaved]=useState(null)
  useEffect(()=>{
    const controller=new AbortController()
    fetch('/reports/'+study+'/'+symbol+'.json',{signal:controller.signal})
      .then(r=>r.json()).then(report=>{
        if(report.symbol===symbol && report.pipeline_version===version)setSaved({study,report})
      }).catch(()=>{})
    return ()=>controller.abort()
  },[symbol,study])
  const r=state.data||(saved?.study===study?saved.report:null)
  const ather=symbol==='ATHERENERG.NS'
  return <div className="research">
    <div className="between"><div className="segments">{['current','paper'].map(k=><button key={k} disabled={ather&&k==='paper'} aria-pressed={study===k} onClick={()=>setStudy(k)}>{k==='current'?'Current model':'2019–24 study'}</button>)}</div>
    {r&&<a download={symbol+'-'+study+'.json'} href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(r,null,2))}>Download report ↓</a>}</div>
    {ather&&<p>Ather has a shorter listing history. No 2019–24 data was available.</p>}
    {state.error&&<p role="alert">{state.error} <button onClick={retry}>Retry</button></p>}
    {state.pending&&!r&&<p>Loading evaluation…</p>}
    {!state.data&&r&&<small>Showing the published evaluation report.</small>}
    {r&&<>
      <small>{r.split[2]} held-out sessions · {day(r.test_start)} – {day(r.end)} · Historical simulation</small>
      {tab==='Backtest'&&<>
        <section><h2>Actual vs predicted close</h2><p>Each estimate uses only the preceding 30 sessions. These results were reconstructed after training, not logged live.</p><Plot data={r.ledger} theme={theme}/></section>
        <BacktestRows key={study} report={r}/>
      </>}
      {tab==='Compare'&&<>
        <section><h2>Same stock, same test dates</h2><p>Lower errors are better. Direction measures how often the sign of the move matched. A flat forecast only matches an unchanged price.</p>
        <div className="scroll"><table><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>MSE (₹²)</th><th>MAPE</th><th>Direction</th></tr></thead><tbody>
        {Object.entries(r.metrics).sort((a,b)=>a[1].mae-b[1].mae).map(([k,v])=><tr key={k} className={k==='CNN-LSTM'?'highlight':''}><td>{k}</td><td>{money(v.mae)}</td><td>{money(v.rmse)}</td><td>{v.mse.toFixed(2)}</td><td>{v.mape.toFixed(2)}%</td><td>{v.direction.toFixed(1)}%</td></tr>)}</tbody></table></div>
        <p>MAE is the average absolute miss in rupees. MSE squares each miss, and RMSE takes its square root. MAPE is the mean absolute percentage error.</p></section>
        {study==='current'&&(ather?<p>No older return models for Ather.</p>:<Archive {...{symbol,revision}}/>)}
      </>}
      {tab==='Method'&&<>
        <section><h2>How the next close is estimated</h2>
        <p>Based on Karthikeyan et al., IJMDES, May 2026. We adapted the paper’s CNN-LSTM to NSE stocks and added a direct connection from the last close to the output.</p>
        {[
          ['01 · Daily prices',r.rows+' usable Yahoo Finance sessions from '+day(r.start)+' through '+day(r.end)+'. Split-adjusted prices. Excluded rows with invalid prices or volume.'],
          ['02 · Prepare inputs','Open, high, low, close, volume and the trailing 20-session mean. Fit Min–Max scaling on training data only. Each example contains 30 sessions × 6 features.'],
          ['03 · Learn patterns','32 convolution filters scan three sessions at a time. Max pooling compresses the sequence. A 24-unit LSTM and 15% dropout feed a dense layer.'],
          ['04 · Estimate the close','The network learns a correction to the last scaled close. Adding it back anchors the estimate to the recent price. We minimize squared next-close error with Adam, then convert the output to rupees.'],
          ['05 · Evaluate','Chronological windows · '+r.split.join(' / ')+' for training, validation and testing. Train through '+day(r.train_end)+', select weights through '+day(r.validation_end)+', then evaluate on later dates.']
        ].map(([k,v])=><article key={k}><strong>{k}</strong><p>{v}</p></article>)}</section>
        <section><h2>Training and validation loss</h2><p>Selected epoch {r.epoch} of {r.loss.length} by minimum validation error. Model selection never uses the test loss.</p><Plot data={r.loss} theme={theme} loss/></section>
      </>}
    </>}
  </div>
}


function Daily({history}){
  const [date,setDate]=useState('')
  const today=new Date().toLocaleDateString('sv-SE',{timeZone:'Asia/Kolkata'})
  const rows=[...(history?.data||[])].reverse().filter(r=>(!date||r.date<=date)&&(r.date!==today||history.market_status==='CLOSED'))
  return <section><div className="between"><h2>Daily closing prices</h2><label>Through <input type="date" value={date} onChange={e=>setDate(e.target.value)}/></label></div>
    <p>Completed daily bars · {history?.source} · {rows.length} sessions</p>
    <div className="scroll"><table><thead><tr>{['Session','Close','Daily move','Open','High','Low','Volume'].map(k=><th key={k}>{k}</th>)}</tr></thead><tbody>
      {rows.map((r,i)=><tr key={r.date}><td>{day(r.date)}</td><td>{money(r.close)}</td><td>{rows[i+1]?((r.close/rows[i+1].close-1)*100).toFixed(2)+'%':'—'}</td><td>{money(r.open)}</td><td>{money(r.high)}</td><td>{money(r.low)}</td><td>{r.volume.toLocaleString('en-IN')}</td></tr>)}
    </tbody></table></div></section>
}

export default function Research(props){
  const {symbol,tab,theme,mode,history,revision,retry}=props
  const state=useResource('/research/'+symbol,revision)
  const [saved,setSaved]=useState(null)
  const [archive,setArchive]=useState(false)
  const [view,setView]=useState('Method')
  const [period,periodChange]=useState(0)
  useEffect(()=>{fetch('/reports/rolling/'+symbol+'.json').then(r=>r.json()).then(setSaved).catch(()=>{})},[symbol])
  if(tab==='History'&&mode==='Daily closes')return <Daily history={history}/>
  const r=state.data||saved
  if(!r)return <p>{state.error||'Loading study…'} <button onClick={retry}>Retry</button></p>
  const name=r.selected, m=r.metrics[name]
  const ledger=r.ledger.slice(-period).map(v=>({...v,'Previous close':v.previous,'CNN-LSTM':v[name]}))
  return <div className="research">
    <div className="between"><h2>{tab==='History'?'Rolling simulation':'Model evaluation'}</h2><a download={symbol+'-evaluation.json'} href={'data:application/json;charset=utf-8,'+encodeURIComponent(JSON.stringify(r))}>Download report ↓</a></div>
    <small>{!state.data?'Saved report · ':''}{day(r.test_start)} – {day(r.end)} · {r.test_count} simulated sessions · {r.folds.length} chronological folds</small>
    <section><h2>{name}{name==='Previous close'?' · Baseline fallback':''}</h2>
      <div className="stats">{[['Price MAE',money(m.mae)],['Baseline MAE',money(r.metrics['Previous close'].mae)],['RMSE',money(m.rmse)],['MAPE',m.mape.toFixed(2)+'%'],['Direction',name==='Previous close'?'No call':m.direction.toFixed(1)+'%'],['80% coverage',m.coverage.toFixed(1)+'%']].map(([k,v])=><div key={k}><small>{k}</small><strong>{v}</strong></div>)}</div>
      <p>{name==='Previous close'?'No learned model passed the selection rules. The estimate carries forward the latest completed close.':`Mean absolute error was ${m.edge.toFixed(2)}% lower than the previous-close baseline. The model won ${m.fold_wins} of ${r.folds.length} folds.`} These dates informed model selection. See Recorded for forecasts made before trading.</p>
    </section>
    {tab==='History'?<>
      <section><div className="between"><h2>Actual vs estimated close</h2><div className="segments">{[30,90,0].map(k=><button key={k} aria-pressed={period===k} onClick={()=>periodChange(k)}>{k||'All'}</button>)}</div></div>
      <Plot data={ledger} label={name} theme={theme}/></section>
      <BacktestRows key={period} label={name} report={{ledger,metrics:{'CNN-LSTM':{direction:100*ledger.filter(v=>Math.sign(v.actual-v.previous)===Math.sign(v[name]-v.previous)).length/ledger.length}}}}/>
    </>:<>
      <section><h2>Can a CNN-LSTM improve on the last close?</h2>
      <p>Yahoo Finance · {r.rows.toLocaleString()} usable daily bars from {day(r.start)}. {r.excluded.length} rejected dates. Windows with incomplete inputs are excluded.</p>
      <div className="flow">{['Daily OHLCV + Nifty','Causal indicators','1D convolution','LSTM memory','Return → next close'].map((k,i)=><strong key={k}>{i+1} · {k}</strong>)}</div>
      <p>Each fold fits scaling on earlier sessions. A later validation block selects the stopping epoch and estimates the 80th percentile of absolute errors relative to price. Predictions on subsequent sessions measure error and range coverage. The final fitted model uses separate stopping and calibration blocks.</p>
      <p>Primary CNN-LSTM MAE {money(r.metrics['CNN-LSTM'].mae)}. Removing Nifty features changed it to {money(r.metrics['CNN-LSTM no index'].mae)}. Keeping only seven core indicators gave {money(r.metrics['CNN-LSTM core'].mae)}. These comparisons measure sensitivity to feature groups.</p></section>
      <section><h2>Matched-date comparison</h2><p>Lowest MAE wins among models beating persistence on average and in a majority of folds. We reject nearly constant changes and models with fewer than 5% up or down calls. Direction is scored separately. Small improvements may be noise.</p>
      <div className="scroll"><table><thead><tr>{['Candidate','MAE','RMSE','Bias','Direction','Up / Down','Fold wins','Eligible'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>
      {Object.entries(r.metrics).sort((a,b)=>a[1].mae-b[1].mae).map(([k,x])=><tr key={k} className={k===name?'highlight':''}><td>{k}</td><td>{money(x.mae)}</td><td>{money(x.rmse)}</td><td>{money(x.bias)}</td><td>{k==='Previous close'?'—':x.direction.toFixed(1)+'%'}</td><td>{x.up} / {x.down}</td><td>{x.fold_wins}</td><td>{x.eligible?'Yes':'No'}</td></tr>)}</tbody></table></div></section>
      <details onToggle={e=>setArchive(e.currentTarget.open)}><summary>Research archive · Original paper study, training curves and earlier experiments</summary>
      {archive&&<><div className="tools">{['Method','Compare','Backtest'].map(t=><button key={t} onClick={()=>setView(t)} aria-pressed={t===view}>{t}</button>)}</div><ArchiveStudy {...props} tab={view}/></>}</details>
    </>}
  </div>
}
