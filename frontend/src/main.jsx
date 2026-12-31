import { lazy, Suspense, useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { Trace, pipelines } from './Trace'
import './style.css'

const Benchmarks = lazy(() => import('./Benchmarks'))
const presets = [['q02','Exact ID'], ['q14','Breaking change'], ['q19','Multi-hop'], ['q25','Unanswerable trap']]

async function api(path, options) {
  const response = await fetch('/api/' + path, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === 'string' ? data.detail : 'Request failed. Check the local API server.')
  }
  return response.json()
}

function Inspector({report, health}) {
  const [pipeline, setPipeline] = useState('adaptive_rag')
  const [question, setQuestion] = useState('q19')
  const [draft, setDraft] = useState('')
  const [live, setLive] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const saved = report?.results.find(r => r.question_id === question && r.trace.pipeline === pipeline)
  const query = saved?.question.question ?? draft
  const trace = live ?? saved?.trace
  function reset(id, value = '') {
    setError('')
    setLive(null)
    setQuestion(id)
    setDraft(value)
  }
  async function run(event) {
    event.preventDefault()
    if (!query.trim() || busy || unavailable) return
    setBusy(true)
    setError('')
    try {
      const data = await api('query', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({query, pipeline})
      })
      setLive(data.trace)
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }
  const unavailable = !health?.index.ready || !health?.generator_ready
  return <>
    <div className="heading">
      <h1>Query inspector</h1>
      <span className="sub">{health?.index.ready ? <><span className="dot"/>Index ready <span className="mono">· {health.index.chunks} chunks</span></> : health ? 'Index unavailable' : 'Checking local index'}</span>
    </div>
    <form className="panel composer" onSubmit={run}>
      <fieldset disabled={busy}>
        <div className="query-grid">
          <label>Query
            <textarea rows="2" value={query} maxLength={1500} placeholder="Ask about a Pydantic migration…"
              onChange={e => reset(null, e.target.value)}
            />
          </label>
          <label>Pipeline
            <select className="mono" value={pipeline} onChange={e => {setPipeline(e.target.value); setLive(null); setError('')}}>
              {pipelines.map(p => <option key={p}>{p}</option>)}
            </select>
          </label>
          <button className="primary" disabled={!query.trim() || busy || !!unavailable}>
            <svg width="15" height="15" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M3 2L14 8L3 14Z"/></svg>
            {busy ? 'Running…' : 'Run live'}
          </button>
        </div>
        <div className="flex flex-wrap items-center gap-2 presets">
          <span className="sub mr-1">Examples</span>
          {presets.map(([id,label]) => <button type="button" key={id} aria-pressed={question === id}
            disabled={!report} onClick={() => reset(id)}>{label}</button>)}
          <span className="ml-auto sub">{unavailable ? 'Live mode requires the index and generator credentials.' : 'Examples load saved traces. Run live uses your API key.'}</span>
        </div>
      </fieldset>
    </form>
    {error && <p role="alert" className="alert">{error}</p>}
    {busy ? <p role="status" className="notice">Running {pipeline} locally and waiting for the generator…</p> :
      trace ? <Trace key={pipeline + query + !!live} trace={trace} source={live ? 'Live run' : 'Saved trace · ' + question}/> :
      <p className="notice">Select a saved example or run a live query to inspect the evidence.</p>}
  </>
}

function App() {
  const [health,setHealth] = useState(null)
  const [report,setReport] = useState(null)
  const [error,setError] = useState('')
  const [bench,setBench] = useState(location.hash === '#benchmarks')
  useEffect(() => {
    api('health').then(setHealth).catch(() => setError('Local API unavailable. Start FastAPI on port 8000 and reload.'))
    api('benchmarks/latest').then(setReport).catch(e => setError(e.message))
    const sync = () => setBench(location.hash === '#benchmarks')
    window.addEventListener('hashchange',sync)
    return () => window.removeEventListener('hashchange',sync)
  },[])
  const tags = [...new Set(health?.corpus_manifest?.files?.map(f => f.tag))].join(' / ')
  return <>
    <header><div className="wrap top">
      <div className="brand">
        <svg width="29" height="29" viewBox="0 0 30 30" fill="none" aria-hidden="true">
          <rect width="30" height="30" rx="6" fill="#1D4ED8"/>
          <path d="M7 9H23M7 15H19M7 21H15" stroke="white" strokeWidth="2.5"/>
        </svg>
        <strong>RAGBench</strong><span className="sub">— Pydantic V1/V2</span>
      </div>
      <nav><a href="#inspector" aria-current={!bench ? 'page' : undefined}>Inspector</a>
        <a href="#benchmarks" aria-current={bench ? 'page' : undefined}>Benchmarks</a></nav>
      <span className="corpus mono">{tags || 'v2.11.0 / v1.10.21'}</span>
    </div></header>
    <main className="wrap">
      {error && <p className="alert" role="alert">{error}</p>}
      <div hidden={bench}><Inspector report={report} health={health}/></div>
      {bench && <Suspense fallback={<p className="notice">Loading charts…</p>}>
        {report ? <Benchmarks report={report}/> : !error && <p className="notice">Loading saved traces…</p>}
      </Suspense>}
    </main>
  </>
}

createRoot(document.getElementById('root')).render(<App/>)
