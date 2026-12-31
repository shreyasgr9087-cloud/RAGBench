"""Cache weights in the workspace without requiring Windows symlinks."""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.config import DENSE, MODELS, RERANK

if __name__ == "__main__":
    for model in (DENSE, RERANK):
        snapshot_download(model, local_dir=MODELS / model,
                          allow_patterns=["*.json", "*.txt", "model.safetensors"],
                          max_workers=3)
