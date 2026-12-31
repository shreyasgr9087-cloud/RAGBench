import json

import pytest
from fastapi.testclient import TestClient

from backend.app import main

client = TestClient(main.app)


def test_no_keys(monkeypatch):
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    health = client.get("/api/health").json()
    assert not any(health["api_keys"].values())
    assert not health["generator_ready"]
    report = client.get("/api/benchmarks/latest")
    assert report.content == main.REPORT.read_bytes()
    assert len(report.json()["results"]) == 90
    assert client.post("/api/query", json={"query": "example"}).status_code == 503


def test_cors_and_validation():
    r = client.options("/api/query", headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "POST"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    for data in ({"query": " "}, {"query": "example", "pipeline": "other"}):
        assert client.post("/api/query", json=data).status_code == 422


@pytest.mark.parametrize("pipeline", main.Query.model_fields["pipeline"].annotation.__args__)
def test_query(monkeypatch, pipeline):
    rows = json.loads(main.REPORT.read_bytes())["results"]
    raw = next(r["trace"] for r in rows if r["trace"]["pipeline"] == pipeline
               and r["question_id"] == ("q25" if pipeline == "adaptive_rag" else "q02"))
    monkeypatch.setattr(main, "configured", lambda: True)
    monkeypatch.setattr(main, "missing_artifacts", lambda: [])
    monkeypatch.setattr(main, "live_graph", lambda: "mock")

    def run(query, selected, graph):
        assert (query, selected, graph) == ("example", pipeline, "mock")
        return main.ExecutionTrace.model_validate(raw)

    monkeypatch.setattr(main, "run_query", run)
    response = client.post("/api/query", json={"query": "example", "pipeline": pipeline})
    assert response.status_code == 200
    assert response.json() == {"trace": raw, "answer": raw["answer"]}
