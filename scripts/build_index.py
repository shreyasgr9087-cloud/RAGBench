"""Run download_models.py and fetch_corpus.py before building offline."""
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.config import DATA, INDEX, MODELS, DENSE
from backend.app.ingestion import chunk_document, tokenize


def main():
    model = SentenceTransformer(str(MODELS / DENSE), local_files_only=True)
    chunks = []
    manifest = json.loads((DATA / "corpus_manifest.json").read_text("utf8"))
    for item in manifest["files"]:
        path = DATA / item["path"]
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(f"Snapshot hash mismatch: {path}")
        chunks.extend(chunk_document(content.decode("utf8").replace("\r\n", "\n"),
                                     item["version"], path.stem, model.tokenizer))
    if len({c.chunk_id for c in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs")
    texts = [c.text for c in chunks]
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=16,
                           show_progress_bar=False)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    INDEX.mkdir(exist_ok=True, parents=True)
    np.save(INDEX / "embeddings.npy", vectors)
    with (INDEX / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)
    with (INDEX / "chunks.jsonl").open("w", encoding="utf8") as f:
        for chunk in chunks:
            print(chunk.model_dump_json(), file=f)
    print(f"Indexed {len(chunks)} chunks, embeddings {vectors.shape} on {model.device}")


if __name__ == "__main__":
    main()
