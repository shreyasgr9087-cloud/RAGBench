import { useState } from 'react'
import { BarChart, Bar, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { pipelines, Trace } from './Trace'

const colors = ['#94a3b8','#475569','#1d4ed8']
const summary = [
  ['Recall@5','recall_at_5'], ['Complete evidence@5','complete_evidence_at_5'],
  ['Fixture accuracy','fixture_accuracy'], ['Correct refusal','correct_refusal_rate'],
  ['False refusal','false_refusal_rate'], ['P50 (ms)','p50_latency_ms'],
  ['P95 (ms)','p95_latency_ms'], ['Calls/query','avg_api_calls']
]
const extra = [
  ['MRR@10','mrr_at_10'], ['Citation validity','citation_validity'], ['Coverage','coverage'],
  ['Retry','retry_rate'], ['Recovery','recovery_rate'], ['Regression','regression_rate'],
  ['Correctness','answer_correctness'], ['Faithfulness','faithfulness'],
  ['Mean backoff (ms)','avg_provider_backoff_ms'], ['Mean rate wait (ms)','avg_rate_limit_wait_ms']
]
const categories = {exact_identifier:'Exact ID', troubleshooting:'Debug', breaking_change:'Change',
  multi_hop:'Multi-hop', unanswerable_trap:'Trap'}
const pct = n => (100*n).toFixed(1)+'%'
const format = (k,n) => n == null ? 'N/A' : k.endsWith('_ms') ? n.toFixed(1)
  : ['avg_api_calls','mrr_at_10'].includes(k) ? n.toFixed(3) : pct(n)

function Summary({metrics,results}) {
  const adaptive = results.filter(r => r.trace.pipeline === 'adaptive_rag')
  const retries = adaptive.filter(r => r.trace.retry_count)
  const stopped = retries.filter(r => !r.trace.usage.some(u => u.stage === 'generate')).length
  const calls = adaptive.reduce((n,r) => n + r.trace.api_calls,0)
  const [more,setMore] = useState(false)
  const cols = more ? [...summary,...extra] : summary
  return <div className="panel">
    <div className="panel-title"><h2>Pipeline comparison</h2>
      <button className="link" onClick={() => setMore(!more)}>{more ? 'Summary metrics' : 'All metrics'}</button></div>
    <div className="overflow-x-auto">
      <table className="summary"><thead><tr><th>Pipeline</th>{cols.map(([title,k]) => <th key={k}>{title}</th>)}</tr></thead>
        <tbody>{pipelines.map((p,i) => <tr key={p}>
          <td><span className="swatch" style={{backgroundColor:colors[i]}}/>{p}</td>
          {cols.map(([,k]) => <td key={k} title={String(metrics[p][k] ?? 'No eligible cases')}>{format(k,metrics[p][k])}</td>)}
        </tr>)}</tbody>
      </table>
    </div>
    <p className="sub px-5 py-3">Inference latency excludes rate-limit waits, provider backoff, failed requests and judging. {!!calls && <>Adaptive used {calls} calls across {adaptive.length} queries. Of {retries.length} retries, {stopped} ended in abstention and {retries.length - stopped} continued to generation.</>}</p>
  </div>
}

function Chart({title,subtitle,data}) {
  return <section className="panel chart">
    <h2>{title}</h2><p className="sub">{subtitle}</p>
    <div className="mt-4 h-52">
      <ResponsiveContainer width="100%" height="100%" minWidth={0}>
        <BarChart data={data} margin={{top:6,right:2,bottom:0,left:0}} barGap={2} barCategoryGap="18%">
          <CartesianGrid vertical={false} stroke="#E2E8F0"/>
          <XAxis dataKey="label" tickLine={false} axisLine={false} tick={{fontSize:11,fill:'#475569'}} interval={0}/>
          <YAxis domain={[0,1]} ticks={[0,.25,.5,.75,1]} width={40} tickFormatter={x => x*100+'%'}
            axisLine={false} tickLine={false} tick={{fontSize:11,fill:'#475569'}}/>
          <Tooltip cursor={{fill:'#F7F8FA'}} formatter={pct} contentStyle={{fontSize:12,border:'1px solid #E2E8F0'}}/>
          {pipelines.map((p,i) => <Bar key={p} dataKey={p} fill={colors[i]} maxBarSize={21} isAnimationActive={false} />)}
        </BarChart>
      </ResponsiveContainer>
    </div>
    <div className="legend mono">{pipelines.map((p,i) => <span key={p}><span className="swatch" style={{backgroundColor:colors[i]}}/>{p}</span>)}</div>
  </section>
}

function Charts({metrics, results}) {
  const series = fn => Object.fromEntries(pipelines.map(p => [p,fn(p)]))
  const data = ['Recall','Complete','Fixtures','Refusal'].map((label,i) =>
    ({label,...series(p => metrics[p][summary[i][1]])}))
  const byCategory = Object.entries(categories).map(([category,label]) => ({label,...series(p => {
    const subset = results.filter(r => r.trace.pipeline === p && r.question.category === category)
    return subset.filter(r => r.trace.answer?.abstained === !r.question.answerable).length / subset.length
  })}))
  return <div className="grid lg:grid-cols-2 gap-4">
    <Chart title="Retrieval & reliability" subtitle="Recall@5, complete evidence, fixture accuracy and correct refusal." data={data}/>
    {results.some(r => r.trace.answer) && <Chart title="Answer or abstain by category" subtitle="Answered answerable questions or refused traps. Six cases per category." data={byCategory}/>}
  </div>
}

function failures({metrics:m}) {
  const checks = {fixture_accuracy:'Fixture', citation_validity:'Citation', correct_refusal_rate:'Missed refusal',
    complete_evidence_at_5:'Evidence', answer_correctness:'Correctness', faithfulness:'Faithfulness'}
  const labels = Object.keys(checks).filter(k => m[k] === false).map(k => checks[k])
  if (m.false_refusal_rate) labels.push('False refusal')
  return labels
}
const filters = {
  'All traces': () => true,
  'Recovered by retry': r => r.metrics.recovery_rate === true,
  'Gate passed on retry': r => r.trace.retry_count && r.trace.decisions.at(-1)?.sufficient,
  'Abstained': r => r.trace.answer?.abstained,
  'Failed': r => failures(r).length > 0
}
function Viewer({rows}) {
  const [filter,setFilter] = useState('All traces')
  const [pipeline,setPipeline] = useState('adaptive_rag')
  const [choice,setChoice] = useState('q24')
  const subset = rows.filter(r => r.trace.pipeline === pipeline && filters[filter](r))
  const row = subset.find(r => r.question_id === choice) ?? subset[0]
  const [raw,setRaw] = useState(false)
  const gateExample = rows.find(filters['Gate passed on retry'])
  return <section className="panel viewer">
    <div className="panel-title">
      <h2>Failure & recovery trace viewer</h2>
      <div className="flex flex-wrap gap-2">
        <select aria-label="Trace pipeline" className="mono" value={pipeline} onChange={e => setPipeline(e.target.value)}>
          {pipelines.map(p => <option key={p}>{p}</option>)}
        </select>
        <select aria-label="Trace filter" value={filter} onChange={e => {setFilter(e.target.value); setChoice('')}}>
          {Object.keys(filters).map(f => <option key={f}>{f}</option>)}
        </select>
      </div>
    </div>
    {!row ? <div className="notice">No matching traces for {pipeline}.
      {filter === 'Recovered by retry' && gateExample && <> Select "Gate passed on retry" for {gateExample.trace.pipeline} {gateExample.question_id} to inspect a gate pass separately.</>}</div> :
    <div className="viewer-grid">
      <aside>
        <h3>{subset.length} matching traces</h3>
        {subset.map(r => <button key={r.question_id} aria-pressed={row === r}
          onClick={() => setChoice(r.question_id)}>
          <span className="mono">{r.question_id} · {r.question.category.replaceAll('_',' ')}</span>
          <span>{r.question.question}</span></button>)}
      </aside>
      <article>
        <h2>{row.question.question}</h2>
        <div className="flex flex-wrap gap-2 mt-3">
          <span className="mono">{row.question_id} · {pipeline}</span>
          {!!row.trace.retry_count && <span className="badge warn">Retried</span>}
          {row.trace.answer?.abstained && <span className="badge fail">Abstained</span>}
          {failures(row).map(f => <span className="fail badge" key={f}>{f} failed</span>)}
          {!failures(row).length && row.trace.answer && <span className="pass badge">Passed</span>}
        </div>
        <p className="sub mt-3"><b>Reference</b> · {row.question.reference_answer}</p>
        {row.fixture && <p className="mono mt-2">Expected {JSON.stringify(row.fixture.actual)} · Predicted {JSON.stringify(row.fixture.prediction)}</p>}
        <Trace key={pipeline+row.question_id} trace={row.trace} source="Saved trace"/>
        <details onToggle={e => setRaw(e.currentTarget.open)}><summary>Question, metrics & judge record</summary>
          {raw && <pre>{JSON.stringify({...row,trace:undefined},null,2)}</pre>}
        </details>
      </article>
    </div>}
  </section>
}

export default function Benchmarks({report}) {
  const fixtureRows = report.results.filter(r => r.fixture)
  const sameFixtureRate = pipelines.every(p => report.metrics[p].fixture_accuracy === report.metrics.naive_dense.fixture_accuracy)
  const dense = fixtureRows.filter(r => r.trace.pipeline === 'naive_dense')
  return <>
    <div className="heading"><h1>Benchmarks</h1><span className="sub mono">Saved run · 30 questions · {report.results.length} traces</span></div>
    <div className="grid gap-4 bench">
      <Summary {...report}/>
      <Charts {...report}/>
      <section className="panel notes">
        <h2>Run notes</h2>
        {report.run_notes?.map(note => <p key={note}>{note}</p>)}
        {report.run_notes && sameFixtureRate && dense.length > 0 && <p>All pipelines passed {dense.filter(r => r.fixture.passed).length}/{dense.length} fixtures ({pct(report.metrics.naive_dense.fixture_accuracy)}). Non-strict JSON let predictions be omitted or mistyped. The primary v2 fix is Groq JSON Schema Structured Outputs with <code>strict: true</code> for <code>qwen/qwen3.8-27b</code>.</p>}
        <p>Judging excludes traps and abstentions. Failed traces include missed evidence groups, false or missed refusals, and failed fixture, citation or judge checks. Recovery requires complete evidence after retry.</p>
      </section>
      <Viewer rows={report.results}/>
    </div>
  </>
}
