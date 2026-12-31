"""Local retrieval. Restart the process after rebuilding the index."""
import pickle
from functools import cache
from time import perf_counter

import numpy as np

from .config import INDEX, MODELS, DENSE, RERANK
from .ingestion import tokenize
from .models import Result


@cache
def _chunks():
    with (INDEX / "chunks.jsonl").open(encoding="utf8") as f:
        return [Result.model_validate_json(line) for line in f]


@cache
def _dense():
    from sentence_transformers import SentenceTransformer

    return (SentenceTransformer(str(MODELS / DENSE), local_files_only=True),
            np.load(INDEX / "embeddings.npy"))


@cache
def _bm25():
    # Only load the trusted local artifact produced by build_index.py.
    with (INDEX / "bm25.pkl").open("rb") as f:
        return pickle.load(f)


@cache
def _cross():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(str(MODELS / RERANK), local_files_only=True)


def _timed(results, stage, start):
    ms = (perf_counter() - start) * 1000
    for result in results:
        result.latency_ms = {**result.latency_ms, stage: ms}
    return results


def _rank(scores, top_k, stage, start):
    chunks = _chunks()
    order = np.argsort(-scores, kind="stable")[:max(0, top_k)]
    results = [chunks[i].model_copy(update={
        f"{stage}_rank": rank, f"{stage}_score": float(scores[i])
    }) for rank, i in enumerate(order, 1)]
    return _timed(results, stage, start)


def retrieve_dense(query: str, top_k=20) -> list[Result]:
    start = perf_counter()
    model, vectors = _dense()
    vector = model.encode(query, normalize_embeddings=True)
    return _rank(vectors @ vector, top_k, "dense", start)


def retrieve_bm25(query: str, top_k=20) -> list[Result]:
    start = perf_counter()
    scores = _bm25().get_scores(tokenize(query))
    return _rank(scores, top_k, "bm25", start)


def fuse_rrf(dense_results, bm25_results, k=60, top_k=15) -> list[Result]:
    start = perf_counter()
    merged = {}
    for stage, hits in (("dense", dense_results), ("bm25", bm25_results)):
        for rank, hit in enumerate(hits, 1):
            if hit.chunk_id not in merged:
                merged[hit.chunk_id] = Result(chunk_id=hit.chunk_id, version=hit.version,
                                              text=hit.text, section=hit.section, rrf_score=0.0)
            result = merged[hit.chunk_id]
            if getattr(result, f"{stage}_rank") is not None:
                continue
            setattr(result, f"{stage}_rank", rank)
            setattr(result, f"{stage}_score", getattr(hit, f"{stage}_score"))
            result.latency_ms.update(hit.latency_ms)
            result.rrf_score += 1 / (k + rank)
    ranked = sorted(merged.values(), key=lambda r: -r.rrf_score)
    return _timed(ranked[:max(0, top_k)], "rrf", start)


def rerank_cross_encoder(query: str, candidates, top_k=5) -> list[Result]:
    if not candidates or top_k <= 0:
        return []
    start = perf_counter()
    scores = _cross().predict([(query, c.text) for c in candidates], batch_size=8,
                              show_progress_bar=False)
    hits = [c.model_copy(update={"rerank_score": float(s)})
            for c, s in zip(candidates, scores, strict=True)]
    hits.sort(key=lambda r: -r.rerank_score)
    return _timed(hits[:top_k], "rerank", start)
