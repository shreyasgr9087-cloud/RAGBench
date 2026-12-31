"""Run with python -m scripts.smoke after building the index."""
from backend.app.retrieval import retrieve_dense, retrieve_bm25, fuse_rrf, rerank_cross_encoder


def main():
    for query in ("V2 replacement for from_orm()",
                  "Why does Optional[str] raise a missing error in V2?"):
        print(query)
        dense = retrieve_dense(query)
        bm25 = retrieve_bm25(query)
        fused = fuse_rrf(dense, bm25)
        reranked = rerank_cross_encoder(query, fused)
        for stage, results in (("dense", dense), ("bm25", bm25),
                               ("rrf", fused), ("rerank", reranked)):
            print(f"{stage:7} {results[0].latency_ms[stage]:9.2f} ms")
            for hit in results[:3]:
                print(f"  {hit.chunk_id:26} {getattr(hit, stage + '_score'):9.5f}  {hit.section}")


if __name__ == "__main__":
    main()
