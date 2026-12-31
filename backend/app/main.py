"""Local HTTP interface. Loading saved reports requires no index or provider."""
import json
import logging
import os
from functools import cache
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import DATA, INDEX, MODELS, DENSE, RERANK
from .graph import Answer, ExecutionTrace, build_graph, run_query
from .llm_client import LLMClient, generator_provider

app = FastAPI(title="RAGBench")
app.add_middleware(GZipMiddleware, minimum_size=1500, compresslevel=4)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://{host}:{port}" for host in ("localhost", "127.0.0.1")
                   for port in (5173, 4173)],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
REPORT = DATA.parent / "benchmarks" / "latest_results.json"


class Query(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    query: str = Field(min_length=1, max_length=1500)
    pipeline: Literal["naive_dense", "hybrid_rerank", "adaptive_rag"] = "adaptive_rag"


class Response(BaseModel):
    answer: Answer
    trace: ExecutionTrace


def missing_artifacts():
    files = [INDEX / name for name in ("chunks.jsonl", "embeddings.npy", "bm25.pkl")]
    files.extend(MODELS / model / "model.safetensors" for model in (DENSE, RERANK))
    return [p.relative_to(DATA).as_posix() for p in files if not p.is_file() or not p.stat().st_size]


def configured():
    try:
        LLMClient.model(generator_provider())
        return True
    except ValueError:
        return False


@app.get("/api/health")
def health():
    missing = missing_artifacts()
    try:
        manifest = json.loads((DATA / "corpus_manifest.json").read_text("utf8"))
    except (OSError, ValueError):
        manifest = None
    count = 0
    if not missing:
        with (INDEX / "chunks.jsonl").open("rb") as chunks:
            count = sum(1 for line in chunks if line.strip())
    return {"index": {"ready": bool(count), "chunks": count, "missing": missing},
            "corpus_manifest": manifest, "benchmarks": REPORT.is_file(),
            "api_keys": {name: bool(os.getenv(name + "_API_KEY")) for name in ("GEMINI", "GROQ")},
            "generator_ready": configured()}


@app.get("/api/benchmarks/latest")
def benchmarks():
    if not REPORT.is_file():
        raise HTTPException(404, "Saved benchmark report is unavailable.")
    return FileResponse(REPORT, media_type="application/json", headers={"Cache-Control": "no-cache"})


@cache
def live_graph():
    return build_graph(LLMClient(), live=True)


@app.post("/api/query")
def query(payload: Query) -> Response:
    if not configured():
        raise HTTPException(503, "Configure the generator model and API key in .env.")
    if missing_artifacts():
        raise HTTPException(503, "Local index or model files are missing. Check /api/health.")
    try:
        trace = run_query(payload.query, payload.pipeline, graph=live_graph())
        return Response(answer=trace.answer, trace=trace)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            raise HTTPException(429, "Provider rate limit reached. Try again later.") from None
        raise HTTPException(502, "Generator request failed. Check provider configuration.") from None
    except httpx.TimeoutException:
        raise HTTPException(504, "The generator timed out.") from None
    except Exception as exc:
        logging.error("Query failed: %s", type(exc).__name__)
        raise HTTPException(502, "Query failed. Check the local index and provider response.") from None
