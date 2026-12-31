import json

import httpx
import pytest

from backend.app import graph
from backend.app.fixtures import FIXTURES, observe, verify
from backend.app.llm_client import LLMClient
from backend.app.models import Result
from backend.app.sufficiency import evaluate, extract
from scripts.run_benchmark import dataset, retrieval_metrics


def hit(text, n=1, value=5.55):
    return Result(chunk_id=f"v2_models_{n:03}", text=text, version="v2",
                  section="Models", rerank_score=value)


def test_gate():
    query = "Why does Optional[str] raise a missing error in V2?"
    signal = extract(query)
    decision = evaluate(signal, [hit("missing optional_value")])
    assert not decision.sufficient and "identifier:Optional" in decision.missing_signals
    good = hit("Optional[str] missing")
    assert evaluate(signal, [good]).sufficient
    assert not evaluate(extract("Optional in V1"), [good]).sufficient
    assert not evaluate(extract("Optional and PostgreSQL latency"), [good]).sufficient
    assert not evaluate(signal, [hit(good.text, value=-4)]).sufficient
    assert extract("parse_obj() from_attributes string_type").identifiers == [
        "from_attributes", "parse_obj", "string_type"]
    assert evaluate(signal, [good, good, hit("other", 3, -1)]).confidence > evaluate(
        signal, [good, good, good]).confidence


class Fake:
    def __init__(self):
        self.stages = []

    def call(self, stage, *args, **kwargs):
        self.stages.append(stage)
        data = ({"query": "ORM"} if stage == "rewrite" else
                {"answer": "Use model_validate", "citations": ["v2_models_001"],
                 "abstained": False})
        return data, dict(api_calls=1, total_tokens=10, cache_hit=False, stage=stage)


@pytest.mark.parametrize("pipeline,first,second,expected", [
    ("naive_dense", False, False, ["generate"]),
    ("hybrid_rerank", False, False, ["generate"]),
    ("adaptive_rag", True, False, ["generate"]),
    ("adaptive_rag", False, True, ["rewrite", "generate"]),
    ("adaptive_rag", False, False, ["rewrite"]),
])
def test_paths(monkeypatch, pipeline, first, second, expected):
    def search(query, pipeline, prior):
        found = first if prior is None else second
        hits = [hit("from_orm" if found else "unrelated")]
        return graph.RetrievalPass(query=query, dense=hits, bm25=[], fused=[], ranked=hits)
    monkeypatch.setattr(graph, "retrieve", search)
    fake = Fake()
    compiled = graph.build_graph(fake)
    trace = graph.run_query("from_orm() V2", pipeline, graph=compiled)
    assert fake.stages == expected
    assert trace.api_calls == len(expected) and trace.token_count == 10 * len(expected)
    if trace.retry_count:
        assert trace.rewritten_query == "ORM from_orm v2"
    if "generate" in expected:
        assert trace.citation_valid
        assert not graph.validate_citations(trace.answer, [hit("other", 2)])
    else:
        assert trace.answer.abstained and trace.decisions[-1].missing_signals
    offline = graph.run_query("from_orm() V2", pipeline, graph=compiled, retrieval_only=True)
    assert not offline.answer and not offline.api_calls and fake.stages == expected


def test_fixtures():
    expected = ["missing", 7, "extra_forbidden", "int_type", {"x": 7},
                [2], "string_pattern_mismatch", "frozen_instance"]
    assert [observe(k) for k in FIXTURES] == expected
    for key, value in zip(FIXTURES, expected, strict=True):
        assert verify(key, value)["passed"]
        assert not verify(key, "arbitrary python source")["passed"]


def test_dataset_and_metrics():
    assert len(dataset()) == 30
    result = retrieval_metrics([["x", "a"], ["b"]], ["z", "a", "b"])
    assert result == dict(recall_at_5=2/3, mrr_at_10=0.5, complete_evidence_at_5=True)
    result = retrieval_metrics([["a"]], ["z"] * 9 + ["a"])
    assert result["mrr_at_10"] == 0.1 and not result["complete_evidence_at_5"]


def test_persistent_cache_and_live_bypass(tmp_path, monkeypatch):
    monkeypatch.setenv("GENERATOR_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "test")
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    requests = []

    def post(url, **kwargs):
        requests.append(url)
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 7, "candidatesTokenCount": 2},
            "candidates": [{"content": {"parts": [{"text": json.dumps({"query": "ok"})}]}}]})

    monkeypatch.setattr(httpx, "post", post)
    db = tmp_path / "cache.db"
    args = ("rewrite", "q", "prompt", ["id"], {"pipeline": "adaptive_rag"})
    assert LLMClient(db).call(*args)[1]["total_tokens"] == 7
    cached = LLMClient(db).call(*args)[1]
    assert cached["cache_hit"] and cached["api_calls"] == cached["total_tokens"] == 0
    assert not LLMClient(db).call(*args, live=True)[1]["cache_hit"]
    LLMClient(db).call(*args, prompt_version="changed")
    assert len(requests) == 3

def test_judge_backoff_and_usage(monkeypatch, tmp_path):
    from backend.app import llm_client
    monkeypatch.setenv("GROQ_MODEL", "judge")
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    client = LLMClient(tmp_path / "cache.db")
    statuses = iter([429, 200])
    backoffs = []
    monkeypatch.setattr(client.limits["GROQ"], "backoff", backoffs.append)

    def post(url, **kwargs):
        assert "groq.com" in url
        return httpx.Response(next(statuses), request=httpx.Request("POST", url),
            headers={"retry-after": "3"}, json={
            "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
            "choices": [{"message": {"content": '{"faithfulness": true}'}}]})

    monkeypatch.setattr(llm_client.httpx, "post", post)
    body, usage = client.call("judge", "q", "test", [], {}, live=False)
    assert backoffs == [3] and body["faithfulness"]
    assert usage["total_tokens"] == 12 and usage["api_calls"] == 2


def test_multi_clause():
    query = "Why is Optional[str] required without a default and is omitted?"
    evidence = [hit("Optional[str] required without default")]
    assert evaluate(extract(query), evidence).sufficient
    assert not evaluate(extract("Optional[str] and model_dump()"), evidence).sufficient


def test_merge_scores_same_question(monkeypatch):
    first, second = hit("first"), hit("second", 2)
    prior = graph.RetrievalPass(query="original", dense=[first], bm25=[], fused=[], ranked=[first])
    monkeypatch.setattr(graph, "retrieve_dense", lambda q, n: [second])
    monkeypatch.setattr(graph, "retrieve_bm25", lambda q: [second])

    def rerank(q, candidates, top_k):
        assert q == "original" and top_k == 2
        assert {c.chunk_id for c in candidates} == {first.chunk_id, second.chunk_id}
        return candidates

    monkeypatch.setattr(graph, "rerank_cross_encoder", rerank)
    assert len(graph.retrieve("rewrite", "adaptive_rag", prior).ranked) == 2


def test_live_safeguards(monkeypatch):
    from scripts.run_benchmark import fingerprint, needs_judge
    monkeypatch.setattr(LLMClient, "model", staticmethod(lambda provider: "fake"))
    assert fingerprint(True, False).startswith("retrieval-only:")
    assert fingerprint(False, True).startswith("live:")
    items = dataset()
    row = {"trace": {"answer": {"abstained": False}}}
    assert sum(needs_judge(q, row) for q in items) == 24
    assert not needs_judge(items[0], dict(row, judge_error="failed"))
    assert not needs_judge(items[0], dict(row, judge_usage={}))
    row["trace"]["answer"]["abstained"] = True
    assert not any(needs_judge(q, row) for q in items)

def test_inference_excludes_waits(tmp_path, monkeypatch):
    from backend.app import llm_client
    from scripts.run_benchmark import aggregate
    from types import SimpleNamespace
    monkeypatch.setenv("GROQ_MODEL", "test")
    monkeypatch.setenv("GROQ_API_KEY", "unused")
    clock = [0.0]
    monkeypatch.setattr(llm_client, "time", SimpleNamespace(
        monotonic=lambda: clock[0], perf_counter=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    client = LLMClient(tmp_path / "cache.db")
    client.limits["GROQ"] = llm_client.Limiter("GROQ")
    client.limits["GROQ"].rpm = 1
    statuses = iter([503, 200])

    def post(url, **kwargs):
        clock[0] += 0.25
        return httpx.Response(next(statuses), request=httpx.Request("POST", url),
            headers={"retry-after": "4"}, json={
            "usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12},
            "choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(httpx, "post", post)
    _, usage = client.call("judge", "q", "prompt", [], {})
    assert usage["provider_backoff_ms"] == 4000
    assert usage["rate_limit_wait_ms"] == 55750
    assert usage["failed_request_ms"] == usage["inference_latency_ms"] == 250
    assert usage["latency_ms"] == 60250
    metrics = aggregate([{"metrics": usage}])
    assert metrics["p50_latency_ms"] == metrics["p95_latency_ms"] == 250


def test_groq_roles(tmp_path, monkeypatch):
    from backend.app.llm_client import provider_limit
    monkeypatch.setenv("GENERATOR_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "mock")
    monkeypatch.setenv("GROQ_GEN_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_GEN_RPM", "4")
    provider_limit.cache_clear()
    client = LLMClient(tmp_path / "cache.db")
    assert client.limits["GROQ_GEN"] is not client.limits["GROQ"]
    assert client.limits["GROQ_GEN"].rpm == 4
    sent = []

    def post(url, **kwargs):
        assert kwargs["headers"]["Authorization"] == "Bearer mock"
        sent.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "choices": [{"message": {"content": "{}"}}]})
    monkeypatch.setattr(httpx, "post", post)
    for stage in ("generate", "rewrite", "judge"):
        client.limits["GROQ_GEN"].window.clear()
        client.call(stage, "q", "prompt", [], {}, live=True)
    assert [x["reasoning_effort"] for x in sent] == ["none", "none", "low"]
    assert [x["model"] for x in sent] == ["qwen/qwen3.8-27b"] * 2 + ["openai/gpt-oss-20b"]
    assert [x["max_completion_tokens"] for x in sent[:2]] == [768, 160]
    provider_limit.cache_clear()


def test_compiled_graph_exposes_routes():
    edges = {(edge.source, edge.target) for edge in graph.build_graph().get_graph().edges}
    assert edges == {
        (graph.START, "identify"), (graph.START, "search"), ("identify", "search"),
        ("search", "gate"), ("search", "generate"), ("search", graph.END),
        ("gate", "rewrite"), ("gate", "abstain"), ("gate", "generate"), ("gate", graph.END),
        ("rewrite", "search"), ("generate", "check"), ("check", graph.END),
        ("abstain", graph.END),
    }
