# RAGBench — Engineering & Design Rules

## Project Identity
**RAGBench** is a budget-aware, CRAG-inspired adaptive retrieval and evaluation engine for **Pydantic V1 -> V2 migration troubleshooting**.
Do NOT market or label this project as literal "Self-RAG" (original Self-RAG fine-tunes reflection tokens). Describe it accurately as a **CRAG-inspired adaptive retrieval pipeline with conditional execution, explicit abstention, and executable evaluation**.

## Stack & Hardware Constraints
- Local machine: Windows, 16 GB RAM, NVIDIA RTX 4050 (6 GB VRAM).
- Backend: Python 3.11+, FastAPI, LangGraph, Pydantic v2, SQLite (cache + run storage), Pytest.
- Local retrieval (ZERO external API calls):
  - Dense embeddings: `sentence-transformers/all-MiniLM-L6-v2` (respect 256-token max length -> chunk at 160-220 tokens with 20-40 token overlap).
  - Sparse retrieval: `rank_bm25` (BM25Okapi) with an identifier-preserving tokenizer (do NOT split underscores like `model_validate` or `from_attributes`).
  - Vector search: exact NumPy cosine similarity (vectors L2-normalized; no heavy vector DB needed for this corpus size).
  - Fusion: Reciprocal Rank Fusion (`k=60`).
  - Reranker: `cross-encoder/ms-marco-MiniLM-L6-v2` (`batch_size=8`).
- External LLMs (STRICT budget discipline):
  - Generator & conditional query rewriter: Gemini via `GEMINI_API_KEY` (`GEMINI_MODEL` env var).
  - Optional judge: Groq via `GROQ_API_KEY` (`GROQ_MODEL` env var) so judge != generator family.
  - Max 2 external LLM calls per online query (0-1 conditional rewrite + 0-1 generation).
  - Deterministic local code ONLY for identifier/version extraction, sufficiency gate, citation ID validation, retrieval metrics, refusal metrics, and executable fixtures.
- Mandatory reliability plumbing:
  - Persistent SQLite response cache keyed on `(query, model, prompt_version, evidence_ids, pipeline_config)`. Never use cached responses when recording live latency (log `cache_hit: bool`).
  - Per-provider token/request rate limiter + exponential backoff with jitter.
  - Resumable benchmark CLI (skip already-completed `(pipeline, question_id)` pairs on restart).
  - Never hardcode or commit API keys; always load from `.env` and ship `.env.example`.

## Frontend Design Rules (React + Vite) — STRICT ANTI-"AI WEBSITE" POLICY
Build a restrained, utilitarian engineering workbench (reference aesthetic: GitHub / Stripe Docs / Datadog light mode).
- **Palette:** Clean white/off-white surfaces (`#FFFFFF`, `#F7F8FA`), crisp 1px borders (`#E2E8F0`), high-contrast slate ink (`#0F172A`, `#475569`), ONE muted functional accent (`#1D4ED8` for active states/links), and semantic status pills only for Pass (`#15803D`), Retry/Warn (`#B45309`), and Abstain/Fail (`#B91C1C`).
- **Typography:** Clean sans-serif (`Inter` or system-ui) for prose; monospace (`JetBrains Mono` / `ui-monospace`) for scores, ranks, latencies, API call counts, chunk IDs, and Python snippets.
- **Layout:** Simple 2-tab top header (`Inspector` | `Benchmarks`). No marketing landing page, no hero banner, no pricing/feature cards.
- **EXPLICITLY BANNED:** Purple/cyan/indigo gradients, dark-mode neon glows, glassmorphism, floating sparkles/robot/brain icons, animated chat bubbles, typing dots, buzzword copy ("AI-Powered", "Supercharge", "Next-Gen").
- **Zero-Key Demo Mode:** The `Benchmarks` tab MUST load precomputed `benchmarks/latest_results.json` by default so anyone can inspect all metrics, charts, and failure traces without an API key.