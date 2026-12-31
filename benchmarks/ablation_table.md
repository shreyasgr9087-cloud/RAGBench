# RAGBench ablation (live)

| Metric | naive_dense | hybrid_rerank | adaptive_rag |
|---|---:|---:|---:|
| recall_at_5 | 0.5208 | 0.7431 | 0.7639 |
| mrr_at_10 | 0.4858 | 0.7583 | 0.8000 |
| complete_evidence_at_5 | 0.5000 | 0.7917 | 0.7917 |
| fixture_accuracy | 0.3750 | 0.3750 | 0.3750 |
| citation_validity | 1.0000 | 1.0000 | 1.0000 |
| correct_refusal_rate | 1.0000 | 1.0000 | 1.0000 |
| false_refusal_rate | 0.1667 | 0.0000 | 0.0833 |
| coverage | 0.6667 | 0.8000 | 0.7333 |
| retry_rate | 0.0000 | 0.0000 | 0.3000 |
| recovery_rate | N/A | N/A | 0.0000 |
| regression_rate | N/A | N/A | N/A |
| answer_correctness | 0.9000 | 0.9167 | 0.9545 |
| faithfulness | 0.9500 | 0.8750 | 0.9091 |
| avg_api_calls | 1.0000 | 1.0000 | 1.0333 |
| avg_provider_backoff_ms | 66.1333 | 0.0000 | 0.0000 |
| avg_rate_limit_wait_ms | 15883.3000 | 18385.9000 | 18080.7333 |
| p50_latency_ms | 665.6699 | 878.3863 | 979.8919 |
| p95_latency_ms | 1206.2665 | 1150.5867 | 1394.0441 |

Retrieval metrics use 24 answerable questions. Recall counts distinct gold chunks. Complete coverage requires a hit in every group, accepting alternatives.

Citation validity covers non-refusals. Fixture accuracy includes all eight probes. Recovery and regression measure changes in complete coverage on retried answerable questions, conditioned on initial failure or success. N/A indicates no eligible observations.

P50/P95 include local search and successful generator or rewrite requests after warm-up. Provider backoff, rate limiting, failed requests and judging are excluded.

Judge metrics cover answered, answerable questions only. Graded counts in column order are 20, 24, 22.

All 90 pairs used Qwen 3.8 27B. Dense q01-q11 used the original shorter prompt and a 384-token completion cap. After two HTTP 400 JSON completion failures on q12, the remaining pairs used a 45-word answer instruction, a list example and a 768-token cap. Treat dense generation comparisons as exploratory. Successful-call totals exclude two rejected requests with unreported token usage.
