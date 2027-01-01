import React,{useEffect,useRef,useState} from 'react'
import {AreaSeries,CandlestickSeries,HistogramSeries,LineSeries,createChart,ColorType} from 'lightweight-charts'
import {day,money,useResource} from './market'

export default function PriceChart({rows:daily,theme,symbol,revision}) {
  const [range,setRange]=useState('1D')
  const intra=['1D','1W'].includes(range)
  const bars=useResource(intra?'/market/'+symbol+'/candles?period='+range:null,revision,true)
  const rows=bars.data?.data||daily
  const ist=t=>new Date(t*1000).toLocaleTimeString('en-GB',{hour:'2-digit',minute:'2-digit',timeZone:'Asia/Kolkata'})
  const chartTime=d=>d.time?d.time+19800:d.date
  const [line,setLine]=useState(false)
  const [average,setAverage]=useState(true)
  const [point,setPoint]=useState(null)
  const ref=useRef()
  useEffect(()=>{
    const root=ref.current
    const style=getComputedStyle(root)
    const color=k=>style.getPropertyValue('--'+k).trim()
    const up=color('green'),down=color('red')
    const chart=createChart(root,{autoSize:true,layout:{background:{type:ColorType.Solid,color:'transparent'},textColor:color('soft'),fontSize:11},
      grid:{vertLines:{visible:false},horzLines:{color:color('line')}},
      rightPriceScale:{borderVisible:false,scaleMargins:{top:.09,bottom:.23}},
      timeScale:{timeVisible:!!bars.data,secondsVisible:false,borderVisible:false,minBarSpacing:.03,fixLeftEdge:true,fixRightEdge:true},handleScroll:{vertTouchDrag:false}})
    const start=new Date(rows.at(-1).date)
    if(intra)start.setUTCDate(start.getUTCDate()-7)
    else start.setUTCMonth(start.getUTCMonth()-({'1M':1,'3M':3,'6M':6,'1Y':12,'5Y':60}[range]))
    const data=intra?(bars.data?rows:daily.slice(-60)):rows.filter(d=>d.date>=start.toISOString().slice(0,10))
    const series=line?chart.addSeries(AreaSeries,{lineColor:up,lineWidth:2,topColor:'#24c99938',bottomColor:'#24c99900'}):
      chart.addSeries(CandlestickSeries,{upColor:up,downColor:down,wickUpColor:up,wickDownColor:down,borderVisible:false})
    series.setData(data.map(d=>({...d,time:chartTime(d),value:d.close})))
    if(average) chart.addSeries(LineSeries,{lineWidth:2,color:color('gold'),lastValueVisible:false,priceLineVisible:false})
      .setData(data.filter(d=>d.ma20!=null).map(d=>({time:chartTime(d),value:d.ma20})))
    const volume=chart.addSeries(HistogramSeries,{priceScaleId:'volume',priceFormat:{type:'volume'},priceLineVisible:false,lastValueVisible:false})
    volume.priceScale().applyOptions({scaleMargins:{top:.83,bottom:0}})
    volume.setData(data.map(d=>({time:chartTime(d),value:d.volume,color:(d.close>=d.open?up:down)+'66'})))
    chart.timeScale().fitContent()
    chart.subscribeCrosshairMove(e=>setPoint(data.find(d=>chartTime(d)===e.time)))
    setPoint(null)
    return ()=>chart.remove()
  },[theme,rows,range,line,average])
  const d=point||rows.at(-1)
  return <>
    <div className="tools"><div className="segments">{['1D','1W','1M','3M','6M','1Y','5Y'].map(k=><button key={k} aria-pressed={range===k} onClick={()=>setRange(k)}>{k}</button>)}</div>
    <div className="segments"><button aria-pressed={!line} onClick={()=>setLine(false)}>Candles</button><button aria-pressed={line} onClick={()=>setLine(true)}>Line</button></div></div>
    {intra&&<small className={bars.error||bars.data?.stale?'caution':''}>{bars.data?
      `5 min · Latest bar ${day(rows.at(-1).date)} ${ist(rows.at(-1).time)} IST · ${bars.error||bars.data.stale?'Stale feed':bars.data.delay_minutes==null?'Delay unknown':'Provider delay '+bars.data.delay_minutes+' min'} · Fetched ${ist(Date.parse(bars.data.retrieved_at)/1000)} IST`:
      (bars.error?'Intraday unavailable':'Loading intraday')+' · Showing 60 daily closes'}</small>}
    <div className="legend"><button aria-pressed={average} onClick={()=>setAverage(!average)}>━ MA20</button>{day(d.date)} {d.time?ist(d.time)+' IST':''} · O {d.open} · H {d.high} · L {d.low} · C {money(d.close)} · Vol {d.volume.toLocaleString('en-IN')}</div>
    <div ref={ref} className="plot"/>
    <a className="attribution" href="https://www.tradingview.com/" target="_blank" rel="noreferrer">Lightweight Charts™ © TradingView, Inc.</a>
  </>
}
