from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
INDEX = DATA / "processed"
MODELS = DATA / "models"
DENSE = "sentence-transformers/all-MiniLM-L6-v2"
RERANK = "cross-encoder/ms-marco-MiniLM-L6-v2"
