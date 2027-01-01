import {useEffect, useState} from 'react'

export const names = {
  RELIANCE: 'Reliance Industries', TCS: 'Tata Consultancy Services', INFY: 'Infosys',
  HDFCBANK: 'HDFC Bank', ICICIBANK: 'ICICI Bank', ATHERENERG: 'Ather Energy'
}
export const version = 'cnn-lstm-price-v1'
export const money = n => Number.isFinite(n) ? '₹' + n.toLocaleString('en-IN',{minimumFractionDigits:2,maximumFractionDigits:2}) : '—'
export const day = d => d ? new Date(d+'T12:00:00').toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric'}) : '—'
export const pct = n => (n>0?'+':'')+n.toFixed(2)+'%'
export const tone = n => n>0?'positive':n<0?'negative':''
export function stored(key, fallback) {
  try { return JSON.parse(localStorage.getItem('sense:'+key)) ?? fallback } catch { return fallback }
}
export function save(key, value) {
  try { localStorage.setItem('sense:'+key, JSON.stringify(value)) } catch { /* private browser */ }
}
const base = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/,'')+'/api'
const cache = new Map()
export function useResource(path, refresh=0, poll=false) {
  const [state, set] = useState({})
  useEffect(()=>{
    if (!path) return
    let disposed=false, timer, active, running=false, resume
    async function load(){
      if (running || disposed || document.hidden) return
      running=true
      clearTimeout(timer)
      const prev=cache.get(path)
      set({path, data:prev?.data, timestamp:prev?.timestamp, pending:true})
      const start=Date.now()
      for(let attempt=0; !disposed; attempt++){
        active=new AbortController()
        const remaining=90000-(Date.now()-start)
        if(remaining<=0){
          set({path,...prev,error:'Connection interrupted. Try again.'})
          break
        }
        const timeout=setTimeout(()=>active.abort(),Math.min(18000,remaining))
        try {
          const r=await fetch(base+path,{signal:active.signal})
          const json=r.headers.get('content-type')?.includes('json') ? await r.json() : null
          if(!r.ok || !json) {
            const msg=typeof json?.detail==='string'?json.detail:'The data service is temporarily unavailable.'
            throw Object.assign(new Error(msg),{stop:!!json && ![429,502,504].includes(r.status)})
          }
          if(disposed) return
          const next={path,data:json,timestamp:Date.now()}
          cache.set(path,next)
          set(next)
          break
        } catch(e) {
          if(disposed) return
          const left=90000-(Date.now()-start)
          if(e.stop || left<1500 || attempt>=6){
            set({path,...prev,error:e.stop?e.message:'Connection interrupted. Try again.'})
            break
          }
          set({path,...prev,pending:true,waking:true})
          await new Promise(resolve=>{resume=resolve;timer=setTimeout(resolve,Math.min(1000*2**attempt,12000,left))})
        } finally {clearTimeout(timeout)}
      }
      running=false
      if(poll && !disposed) timer=setTimeout(load,60000)
    }
    const visible=()=>{if (!document.hidden && (poll || !cache.has(path))) load()}
    document.addEventListener('visibilitychange',visible)
    load()
    return ()=>{disposed=true;active?.abort();clearTimeout(timer);resume?.();document.removeEventListener('visibilitychange',visible)}
  },[path,refresh,poll])
  return state.path===path?state:{...cache.get(path),pending:!!path}
}

