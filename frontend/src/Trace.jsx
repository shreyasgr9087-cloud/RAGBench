import { Fragment, useRef, useState } from 'react'

export const pipelines = ['naive_dense','hybrid_rerank','adaptive_rag']
const number = (value, digits) => value == null ? '—' : value.toFixed(digits)
const time = n => n.toLocaleString('en-US', {maximumFractionDigits:1}) + ' ms'

function Telemetry({trace, gate}) {
  const sum = regex => Object.entries(trace.stage_ms).reduce((acc,[key,n]) => acc + (regex.test(key) ? n : 0),0)
  const fields = [
    ['Total latency', time(trace.latency_ms)],
    ['Retrieval', time(sum(/^(dense|bm25|rrf)_/))],
    ['Rerank', time(sum(/^rerank_/))],
    ['LLM', time(sum(/^(generate|rewrite)$/))],
    ['API calls', trace.api_calls],
    ['Retry triggered', trace.retry_count ? 'Yes' : 'No', trace.retry_count ? 'warn' : ''],
    ['Gate decision', !gate ? 'Skipped' : gate.sufficient ? 'Sufficient' : 'Insufficient', !gate ? '' : gate.sufficient ? 'pass' : 'fail']
  ]
  return <dl className="telemetry">
    {fields.map(([key,value,status]) => <div key={key}><dt>{key}</dt><dd className="mono">
      <span className={status ? 'badge '+status : ''}>{value}</span></dd></div>)}
  </dl>
}

export function Trace({trace,source}) {
  const {answer, evidence, passes, decisions} = trace
  const gate = decisions.at(-1)
  const [expanded,setExpanded] = useState(null)
  const [view,setView] = useState('evidence')
  const [raw,setRaw] = useState(false)
  const table = useRef(null)
  const rows = view === 'evidence' ? evidence : passes[Number(view)].ranked
  function reveal(id) {
    setView('evidence')
    setExpanded(id)
    requestAnimationFrame(() => table.current?.querySelector('[aria-expanded="true"]')?.scrollIntoView({block:'center'}))
  }
  return <section className="trace">
    <div className={'panel result '+(answer?.abstained ? 'abstention' : '')}>
      <div className="answer">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-3">
            <h2>{answer?.abstained ? 'Explicit abstention' : 'Answer'}</h2>
            {trace.citation_valid != null && <span className={'badge '+(trace.citation_valid ? 'pass' : 'fail')}>
              {trace.citation_valid ? 'Citations valid' : 'Invalid citation'}</span>}
          </div>
          <span className="sub mono">{source}</span>
        </div>
        <p>{answer?.answer.split(/(`[^`]+`)/g).map((s,i) => i%2 ? <code key={i}>{s.slice(1,-1)}</code> : s) ?? 'No generated answer in this trace.'}{' '}
          {answer?.citations.map(id => <button key={id} className="cite mono"
            disabled={!evidence.some(c => c.chunk_id === id)} onClick={() => reveal(id)}>[{id}]</button>)}
        </p>
        {gate?.missing_signals.length > 0 && <div className="flex gap-2 items-center flex-wrap mt-3">
          <b>Missing signals</b>{gate.missing_signals.map(s => <code key={s}>{s}</code>)}
        </div>}
      </div>
      <Telemetry trace={trace} gate={gate}/>
      <div className="time-note sub mono">Inference {time(trace.inference_latency_ms)} · Rate limit wait {time(trace.rate_limit_wait_ms)} · Backoff {time(trace.provider_backoff_ms)} · {trace.token_count} tokens</div>
    </div>
    {trace.rewritten_query && <div className="panel compare">
      {[trace.original_query,trace.rewritten_query].map((q,i) => <div key={i}>
        <h3>{i ? 'Rewritten query' : 'Original query'}</h3>
        <p>{q}</p><span className={'badge '+(decisions[i].sufficient ? 'pass' : 'warn')}>
          {decisions[i].sufficient ? 'Sufficient' : 'Insufficient'} · {decisions[i].confidence}</span>
      </div>)}
    </div>}
    <div className="panel evidence">
      <div className="panel-title">
        <h2>Retrieved chunks <span className="count mono">{rows.length}</span></h2>
        <select aria-label="Evidence pass" value={view} onChange={e => {setView(e.target.value); setExpanded(null)}}>
          <option value="evidence">Final evidence</option>
          {passes.map((pass,i) => <option key={i} value={i}>{i ? 'Merged ranking' : 'Initial ranking'} ({pass.ranked.length})</option>)}
        </select>
      </div>
      <div className="overflow-x-auto">
        <table ref={table} className="chunks">
          <thead><tr>{['Chunk ID','Version','BM25 rank','Dense rank','RRF score','Cross-encoder score'].map(h => <th key={h}>{h}</th>)}</tr></thead>
          <tbody>{rows.map(c => {
            const open = c.chunk_id === expanded
            const toggle = () => setExpanded(open ? null : c.chunk_id)
            return <Fragment key={c.chunk_id}>
              <tr className={open ? 'selected' : ''} onClick={toggle}>
                <td><button aria-expanded={open}><span className="caret" aria-hidden="true">{open ? '⌄' : '›'}</span>{c.chunk_id}</button></td>
                <td><span className="version">{c.version}</span></td><td>{c.bm25_rank ?? '—'}</td><td>{c.dense_rank ?? '—'}</td>
                <td>{number(c.rrf_score,5)}</td><td>{number(c.rerank_score,4)}</td>
              </tr>
              {open && <tr><td colSpan={6} className="detail"><pre>{c.text}</pre></td></tr>}
            </Fragment>
          })}</tbody>
        </table>
      </div>
    </div>
    <details onToggle={e => setRaw(e.currentTarget.open)}>
      <summary>Full execution trace <span className="mono">JSON</span></summary>
      {raw && <pre>{JSON.stringify(trace,null,2)}</pre>}
    </details>
  </section>
}
