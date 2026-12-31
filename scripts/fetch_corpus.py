"""Download the pinned Markdown snapshot. Run from any working directory."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = {
    "v2.11.0": [
        "migration", "errors/validation_errors", "concepts/models",
        "concepts/fields", "concepts/config", "concepts/validators",
        "concepts/serialization", "concepts/strict_mode",
    ],
    "v1.10.21": ["usage/models", "usage/model_config", "usage/validators"],
}


def download(source):
    tag, name = source
    version = tag.split(".")[0]
    path = f"docs/{name}.md"
    url = f"https://raw.githubusercontent.com/pydantic/pydantic/{tag}/{path}"
    with urlopen(url, timeout=45) as response:
        content = response.read()
    if not content.decode("utf-8").strip():
        raise ValueError(f"Empty document: {url}")
    return dict(version=version, tag=tag, url=url, path=f"raw/{version}/{path}",
                downloaded_at=datetime.now(timezone.utc).isoformat(),
                sha256=hashlib.sha256(content).hexdigest()), content


def main():
    sources = [(tag, name) for tag, names in SOURCES.items() for name in names]
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(download, sources))
    for item, content in files:
        dest = DATA / item["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        print(item["tag"], dest.name, len(content))
    manifest = {"files": [item for item, _ in files]}
    (DATA / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
