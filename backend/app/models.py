from pydantic import BaseModel, Field
from typing import Literal


class Chunk(BaseModel):
    chunk_id: str
    version: Literal["v1", "v2"]
    section: str
    text: str


class Result(Chunk):
    dense_rank: int | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
