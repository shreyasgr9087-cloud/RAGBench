# RAGBench — Pydantic V1/V2

Pydantic migration questions often combine an obsolete method, a new configuration flag and a runtime error. A relevant-looking paragraph can still describe the wrong version or leave out a required step.

Naive RAG sends the five nearest chunks straight to a generator, while RAGBench's CRAG-inspired adaptive pipeline checks the evidence, allows one conditional rewrite and explicitly abstains if the second pass still falls short.

**Explore without credentials.** [Benchmarks](http://127.0.0.1:5173/#benchmarks) reads the [saved run](benchmarks/latest_results.json) through FastAPI. [Inspector](http://127.0.0.1:5173/#inspector) opens a saved multi-hop example. Select a citation to see the source and ranks. Within the UI, only **Run live** contacts the configured generator.

## Conditional retrieval

```mermaid
flowchart TD
    Q[Migration question] --> P{Pipeline}
    P -->|naive_dense| D[Dense top 5]
    P -->|hybrid_rerank| H[Dense + BM25, RRF top 15, rerank top 5]
    P -->|adaptive_rag| X[Extract identifiers, versions and clauses]
    X --> R[Hybrid retrieval and reranking]
    R --> G{Sufficient evidence?}
    G -->|Yes| A[Generate with chunk IDs]
    G -->|No| B{Already retried?}
    B -->|No| W[Rewrite once, preserve constraints]
    W --> M[Search again, merge and rerank against original query]
    M --> G
    B -->|Yes| S[Abstain with missing signals]
    D --> A
    H --> A
    A --> C[Validate citation IDs on non-refusals]
    C --> T[Execution trace]
    S --> T
```

The [manifest](data/corpus_manifest.json) pins 11 Markdown files from Pydantic v2.11.0 and v1.10.21. The index contains 620 heading-aware chunks, with a target of 160–220 WordPiece tokens and 25-token overlap for long sections. Short sections stay intact. Retrieval uses normalized 384-dimensional MiniLM vectors, exact NumPy cosine search and identifier-preserving BM25. RRF uses k = 60. The cross-encoder scores batches of eight.

The deterministic gate scales the top logit, checks the top-three score gap and requires identifier, version and clause coverage. Its confidence is heuristic. The same local corpus supports all three paths. Only the top five chunks reach generation. The runner retains deeper rankings for MRR@10.

## Verified live run

[30 questions](data/golden_dataset.json) × 3 pipelines = 90 traces. Six questions each cover exact identifiers, troubleshooting, breaking changes, multi-hop requests and unanswerable traps. Qwen 3.8 27B generated answers and rewrites. GPT-OSS 20B judged answered, answerable cases only. Both ran through Groq. The eight trusted Python probes ran against Pydantic 2.14.1, a later release than the documentation snapshot. The probes compare typed predictions with observed values or error codes and never execute generated code.

The table preserves the numbers in the saved JSON `metrics` object. Rates are fractions. A dash means no eligible observations.

| Metric | naive_dense | hybrid_rerank | adaptive_rag |
|---|---:|---:|---:|
| recall_at_5 | 0.5208333333333334 | 0.7430555555555556 | 0.7638888888888888 |
| mrr_at_10 | 0.48581349206349206 | 0.7583333333333333 | 0.8 |
| complete_evidence_at_5 | 0.5 | 0.7916666666666666 | 0.7916666666666666 |
| fixture_accuracy | 0.375 | 0.375 | 0.375 |
| citation_validity | 1.0 | 1.0 | 1.0 |
| correct_refusal_rate | 1.0 | 1.0 | 1.0 |
| false_refusal_rate | 0.16666666666666666 | 0.0 | 0.08333333333333333 |
| coverage | 0.6666666666666666 | 0.8 | 0.7333333333333333 |
| retry_rate | 0.0 | 0.0 | 0.3 |
| recovery_rate | — | — | 0.0 |
| regression_rate | — | — | — |
| answer_correctness | 0.9 | 0.9166666666666666 | 0.9545454545454546 |
| faithfulness | 0.95 | 0.875 | 0.9090909090909091 |
| avg_api_calls | 1.0 | 1.0 | 1.0333333333333334 |
| avg_provider_backoff_ms | 66.13333333322468 | 0.0 | 0.0 |
| avg_rate_limit_wait_ms | 15883.300000000114 | 18385.900000000158 | 18080.73333333353 |
| p50_latency_ms | 665.6699000050139 | 878.3863000026031 | 979.8918999986199 |
| p95_latency_ms | 1206.2665000030393 | 1150.5866750034327 | 1394.044140000551 |

**Retrieval.** Across 24 answerable questions, adaptive retrieval led on Recall@5 and MRR@10. Hybrid and adaptive both covered every required evidence group on 19/24 questions, compared with 12/24 for dense. Recall counts distinct gold chunks. Complete evidence requires at least one hit per group, so alternative chunks can satisfy a group without maximizing recall.

**Refusals and judging.** All three refused all six traps. Hybrid answered all 24 answerable questions. Adaptive refused two and dense refused four. The correctness denominators are 20, 24 and 22 respectively. Adaptive scored 21/22 and hybrid 22/24, so the higher adaptive fraction came with fewer correct answers overall. Citation validity checks IDs against supplied evidence. It cannot establish factual support.

**Latency and calls.** P50 and P95 measure local search and reranking plus successful rewrite and generation requests after warm-up. They exclude rate-limit waits, provider backoff, failed attempts and judging. Inspector's total latency includes waits. Adaptive retried 9/30 questions (30%). It generated immediately on 21, spent only a rewrite on eight subsequent abstentions, and spent two calls on q24. That gives (21 + 8 + 2) / 30 = 31/30, displayed as 1.033 calls/query. Hybrid was faster at both percentiles.

**Budget.** The saved traces contain 82 generations and nine rewrites (85,600 reported Qwen tokens), plus 66 judge calls (60,559 reported GPT-OSS tokens). Two rejected Qwen requests bring its HTTP request count to 93. Their token usage was unavailable. One connection failed before sending.

### Limitations and next experiment

- Dense q01–q11 used a 384-token completion cap and the original wording. Two HTTP 400 JSON completion-limit errors on q12 led to a 768-token cap, a 45-word answer instruction and a list example for subsequent requests. Dense generation comparisons are exploratory. A future controlled run should use one prompt and cap throughout.
- All pipelines passed **3/8 executable fixtures (37.5%)**. Non-strict JSON allowed omitted predictions, quoted error codes and strings such as `"[2]"` where the probe expected the array `[2]`. Abstentions and incorrect behavior predictions also count as misses. The primary v2 fix is [Groq JSON Schema Structured Outputs](https://console.groq.com/docs/structured-outputs) with `strict: true` for `qwen/qwen3.8-27b`, a required prediction field and constrained result types. Keep runtime verification because a schema cannot guarantee the right value.
- Three answerable retries started with incomplete evidence and none recovered every group. No eligible retry began with complete coverage, so regression is undefined. The dataset is small and specific to these pinned docs.

## Two saved adaptive traces

**q24 · Gate recovered after retry, evidence still incomplete.** “How do I replace parse_raw() for JSON input and json() for output in V2?” The first pass missed `parse_raw`. The rewrite was “How to replace parse_raw() for JSON input and json() for output in v2”. The gate went from 0.327 to 0.7571 and passed. The answer recommended `model_validate_json()` and `model_dump_json()`, citing `v2_migration_014` and `v2_migration_022`. The judge accepted the answer. Required chunk `v2_migration_013` remained absent, so this is a gate and answer recovery, with zero strict evidence recoveries. In the viewer choose **adaptive_rag → Gate passed on retry**. The **Recovered by retry** filter uses complete evidence and has no matches.

**q25 · Explicit abstention.** “Which V2 model_validate_async() timeout should I set for PostgreSQL queries?” Rewriting to “V2 model_validate_async() timeout configuration for PostgreSQL queries” left weak reranker evidence and missing terms `model_validate_async` and `PostgreSQL`. Both gate scores were 0.1. The graph spent one rewrite, zero generation calls and zero judge calls.

## Local setup

Use Python 3.11+ and Node 22.12+ with npm. Commands below use PowerShell from the repository root. The saved report needs neither model downloads nor API keys.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location frontend
npm.cmd ci
npm.cmd run build
Set-Location ..
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start Vite in a second terminal from the repository root.

```powershell
Set-Location frontend
npm.cmd run dev -- --host 127.0.0.1
```

Open [the workbench](http://127.0.0.1:5173) or [FastAPI docs](http://127.0.0.1:8000/docs). Vite proxies `/api` to port 8000. Keep this unauthenticated development server on loopback.

| Endpoint | Behavior |
|---|---|
| `GET /api/health` | Index and model file status, chunk count, pinned manifest and key-presence booleans |
| `GET /api/benchmarks/latest` | Saved JSON, no credentials or retrieval required |
| `POST /api/query` | Accepts `{"query":"What replaced parse_obj() in V2?","pipeline":"adaptive_rag"}` and returns `answer` plus `trace`. Uses live provider quota. |

### Local retrieval and tests

If the ignored model and index files are absent, download weights and pinned sources first. The build checks source hashes. Restart the API after rebuilding.

```powershell
.\.venv\Scripts\python.exe scripts/download_models.py
.\.venv\Scripts\python.exe scripts/fetch_corpus.py
.\.venv\Scripts\python.exe scripts/build_index.py
.\.venv\Scripts\python.exe -m scripts.smoke
.\.venv\Scripts\python.exe -m pytest -q
```

### Optional live mode

Copy `.env.example` to `.env` only if absent. Set the key locally, never in frontend variables. The saved run used the following configuration.

```dotenv
GENERATOR_PROVIDER=groq
GROQ_GEN_MODEL=qwen/qwen3.8-27b
GROQ_GEN_RPM=4
GROQ_GEN_TPM=8000
GROQ_MODEL=openai/gpt-oss-20b
```

Set `GROQ_API_KEY` for this configuration. The provider uses separate generation and judge rate limiters. Alternatively set `GENERATOR_PROVIDER=gemini`, `GEMINI_MODEL` and `GEMINI_API_KEY`. Restart Uvicorn after changes. The judge runs only in live benchmarking with a Groq key. Online adaptive queries allow one rewrite and one generation.

### Reproducing a benchmark later

**Both modes overwrite the latest report and ablation table on completion.** Preserve the supplied files before running another experiment. Viewing the saved results requires neither command. Check request and token quotas before live evaluation.

```powershell
# Local retrieval only, no provider calls
.\.venv\Scripts\python.exe scripts/run_benchmark.py --retrieval-only

# Live generation and optional judging, consumes provider quota
.\.venv\Scripts\python.exe scripts/run_benchmark.py
```

Restart the same command to resume completed pairs in `data/runs.db`. The fingerprint includes mode, code, dataset, index and models. Changes can start a new run. Use `--fresh` only to deliberately clear that configuration's checkpoints. Live timing bypasses response-cache reads. Keep `.env`, local SQLite files and model weights out of version control.
