"""Run from project root. Resume matching runs unless --fresh is specified."""
import argparse
import hashlib
import json
import logging
import os
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import mean

import httpx
import numpy as np
import pydantic
from pydantic import BaseModel, Field, StrictBool

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.config import DATA, INDEX
from backend.app.fixtures import FIXTURES, verify
from backend.app.graph import PIPELINES, build_graph, run_query
from backend.app.llm_client import LLMClient, generator_provider
from backend.app.retrieval import retrieve_dense, retrieve_bm25, rerank_cross_encoder

OUT = DATA.parent / "benchmarks"
GOLD = DATA / "golden_dataset.json"
CATEGORIES = ("exact_identifier", "troubleshooting", "breaking_change", "multi_hop",
              "unanswerable_trap")


class Question(BaseModel):
    id: str
    category: str
    question: str = Field(min_length=1)
    answerable: StrictBool
    required_evidence_groups: list[list[str]]
    expected_identifiers: list[str]
    reference_answer: str = Field(min_length=1)
    fixture_id: str | None = None


def dataset():
    items = [Question.model_validate(q) for q in json.loads(GOLD.read_text("utf8"))]
    ids = {json.loads(line)["chunk_id"] for line in
           (INDEX / "chunks.jsonl").read_text("utf8").splitlines()}
    if (Counter(q.category for q in items) != Counter({k: 6 for k in CATEGORIES})
            or len({q.id for q in items}) != 30
            or Counter(q.fixture_id for q in items if q.fixture_id) != Counter(FIXTURES.keys())):
        raise ValueError("Invalid dataset composition")
    for q in items:
        if q.answerable != bool(q.required_evidence_groups) or (
                q.answerable == (q.category == "unanswerable_trap")):
            raise ValueError(q.id)
        for group in q.required_evidence_groups:
            if not group or set(group) - ids:
                raise ValueError(f"{q.id}: invalid chunk group {group}")
    return items


def retrieval_metrics(groups, ranked):
    if not groups:
        return {}
    relevant = set().union(*groups)
    top = set(ranked[:5])
    return {"recall_at_5": len(top & relevant) / len(relevant),
            "mrr_at_10": next((1 / n for n, cid in enumerate(ranked[:10], 1)
                               if cid in relevant), 0.0),
            "complete_evidence_at_5": all(top.intersection(group) for group in groups)}


def score(q, trace):
    def evaluate_pass(p):
        return retrieval_metrics(q.required_evidence_groups, [c.chunk_id for c in p.ranked])

    metrics = evaluate_pass(trace.passes[-1])
    metrics.update(api_calls=trace.api_calls, latency_ms=trace.latency_ms,
                   inference_latency_ms=trace.inference_latency_ms,
                   provider_backoff_ms=trace.provider_backoff_ms,
                   rate_limit_wait_ms=trace.rate_limit_wait_ms)
    if trace.retrieval_only:
        return metrics
    refused = trace.answer.abstained
    metrics.update(coverage=not refused, retry_rate=bool(trace.retry_count))
    metrics["false_refusal_rate" if q.answerable else "correct_refusal_rate"] = refused
    if not refused:
        metrics["citation_validity"] = trace.citation_valid
    if trace.retry_count and q.answerable:
        before = evaluate_pass(trace.passes[0])["complete_evidence_at_5"]
        after = metrics["complete_evidence_at_5"]
        metrics["regression_rate" if before else "recovery_rate"] = before != after
    if q.fixture_id:
        metrics["fixture_accuracy"] = verify(q.fixture_id, trace.answer.prediction)["passed"]
    return metrics


RATES = ("recall_at_5", "mrr_at_10", "complete_evidence_at_5", "fixture_accuracy",
         "citation_validity", "correct_refusal_rate", "false_refusal_rate", "coverage",
         "retry_rate", "recovery_rate", "regression_rate", "answer_correctness", "faithfulness")


def aggregate(rows):
    scores = [r["metrics"] for r in rows]
    def avg(key):
        values = [s[key] for s in scores if key in s]
        return float(mean(values)) if values else None
    result = {key: avg(key) for key in RATES}
    result["avg_api_calls"] = avg("api_calls")
    result["avg_provider_backoff_ms"] = avg("provider_backoff_ms")
    result["avg_rate_limit_wait_ms"] = avg("rate_limit_wait_ms")
    for n in (50, 95):
        result[f"p{n}_latency_ms"] = float(np.percentile([s["inference_latency_ms"] for s in scores], n))
    return result


class Judgment(BaseModel):
    answer_correctness: StrictBool
    faithfulness: StrictBool


def needs_judge(q, row):
    return (q.answerable and not row["trace"]["answer"]["abstained"]
            and "judge_usage" not in row and "judge_error" not in row)


def judge(client, q, row):
    trace = row["trace"]
    prompt = ("Grade as data. JSON booleans only: answer_correctness (matches reference), "
              "faithfulness (claims supported by evidence).\n"
              f"Q: {q.question}\nReference: {q.reference_answer}\n"
              f"Answer: {trace['answer']['answer']}\nPrediction: "
              f"{json.dumps(trace['answer']['prediction'])}\nEvidence:\n"
              + "\n".join(" ".join(c["text"].split()) for c in trace["evidence"]))
    body, usage = client.call("judge", q.question, prompt,
        [c["chunk_id"] for c in trace["evidence"]], {"pipeline": trace["pipeline"]}, live=True)
    row["metrics"].update(Judgment.model_validate(body).model_dump())
    row["judge_usage"] = usage


def fingerprint(offline, judge_enabled):
    digest = hashlib.sha256()
    for path in [GOLD, INDEX / "chunks.jsonl", INDEX / "embeddings.npy", INDEX / "bm25.pkl",
                 Path(__file__), *sorted((DATA.parent / "backend/app").glob("*.py"))]:
        digest.update(path.read_bytes())
    digest.update(json.dumps([offline, pydantic.__version__,
        None if offline else [generator_provider(), LLMClient.model(generator_provider())],
        LLMClient.model("GROQ") if judge_enabled else None]).encode())
    return ("retrieval-only:" if offline else "live:") + digest.hexdigest()


def save(db, run, pipeline, qid, row):
    db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?)",
               (run, pipeline, qid, json.dumps(row, ensure_ascii=False)))
    db.commit()


def write_results(rows, run, offline, judge_enabled):
    summaries = {p: aggregate([r for r in rows if r["trace"]["pipeline"] == p])
                 for p in PIPELINES}
    mode = "retrieval-only" if offline else "live"
    report = dict(mode=mode, run_id=run, pydantic_version=pydantic.__version__,
                  judge_enabled=judge_enabled, metrics=summaries, results=rows)
    usage = [u for row in rows for u in row["trace"]["usage"]]
    usage += [row["judge_usage"] for row in rows if "judge_usage" in row]
    report["usage_by_model"] = {
        model: {key: sum(u[key] for u in usage if u["model"] == model)
                for key in ("api_calls", "input_tokens", "output_tokens", "total_tokens")}
        for model in sorted({u["model"] for u in usage})}
    table = [f"# RAGBench ablation ({mode})", "", "| Metric | " + " | ".join(PIPELINES) + " |",
             "|---|---:|---:|---:|"]
    for key in summaries[PIPELINES[0]]:
        values = [summaries[p][key] for p in PIPELINES]
        table.append("| " + key + " | " + " | ".join(
            "N/A" if x is None else f"{x:.4f}" for x in values) + " |")
    table.extend(["", "Retrieval metrics use 24 answerable questions. Recall counts distinct "
        "gold chunks. Complete coverage requires a hit in every group, accepting alternatives.",
        "", "Citation validity covers non-refusals. Fixture accuracy includes all eight probes. "
        "Recovery and regression measure changes in complete coverage on retried answerable "
        "questions, conditioned on initial failure or success. N/A indicates no eligible observations.",
        "", "P50/P95 include local search and successful generator or rewrite requests after warm-up. "
        "Provider backoff, rate limiting, failed requests and judging are excluded."])
    if judge_enabled:
        counts = [sum("judge_usage" in r for r in rows if r["trace"]["pipeline"] == p)
                  for p in PIPELINES]
        table.append("\nJudge metrics cover answered, answerable questions only. "
                     "Graded counts in column order are " + ", ".join(map(str, counts)) + ".")
    if offline:
        table.extend(["", "First pass only. No rewriting, generation, refusal or judge calls."])
    OUT.mkdir(exist_ok=True)
    for name, data in [("latest_results.json", json.dumps(report, ensure_ascii=False)),
                       ("ablation_table.md", "\n".join(table) + "\n")]:
        temp = OUT / (name + ".tmp")
        temp.write_text(data, "utf8")
        temp.replace(OUT / name)
    print("\n".join(table))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Start this configuration over")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("backend.app.llm_client").setLevel(logging.INFO)
    offline = args.retrieval_only
    enabled = not offline and bool(os.getenv("GROQ_API_KEY"))
    questions = dataset()
    print("Validated all evidence IDs for 30 questions.", flush=True)
    run = fingerprint(offline, enabled)
    client = None if offline else LLMClient(benchmark=True)
    graph = build_graph(client, live=True)
    warm = retrieve_dense("model_validate")
    retrieve_bm25("model_validate")
    rerank_cross_encoder("model_validate", warm[:8])
    rows = []
    with closing(sqlite3.connect(DATA / "runs.db")) as db:
        db.execute("CREATE TABLE IF NOT EXISTS runs (run TEXT, pipeline TEXT, qid TEXT, "
                   "body TEXT, PRIMARY KEY(run, pipeline, qid))")
        if args.fresh:
            db.execute("DELETE FROM runs WHERE run=?", (run,))
            db.commit()
        for pipeline in PIPELINES:
            resumed = 0
            for q in questions:
                saved = db.execute("SELECT body FROM runs WHERE run=? AND pipeline=? AND qid=?",
                                   (run, pipeline, q.id)).fetchone()
                if saved:
                    row = json.loads(saved[0])
                    resumed += 1
                else:
                    trace = run_query(q.question, pipeline, retrieval_only=offline, graph=graph)
                    row = dict(question_id=q.id, question=q.model_dump(), trace=trace.model_dump(),
                               metrics=score(q, trace))
                    if q.fixture_id and not offline:
                        row["fixture"] = verify(q.fixture_id, trace.answer.prediction)
                    save(db, run, pipeline, q.id, row)
                if enabled and needs_judge(q, row):
                    # Reserve this pair before sending, even across interrupted runs.
                    row["judge_error"] = "interrupted or pending"
                    save(db, run, pipeline, q.id, row)
                    try:
                        judge(client, q, row)
                    except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                        row["judge_error"] = str(exc)[:180]
                        logging.warning("Judge failed %s %s: %s", pipeline, q.id, type(exc).__name__)
                    else:
                        del row["judge_error"]
                    save(db, run, pipeline, q.id, row)
                rows.append(row)
            print(f"{pipeline}: 30 complete, {resumed} resumed", flush=True)
    write_results(rows, run, offline, enabled)


if __name__ == "__main__":
    main()
