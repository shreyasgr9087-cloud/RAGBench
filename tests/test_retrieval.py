import re

import pytest

from backend.app.ingestion import chunk_document, tokenize
from backend.app.models import Result
from backend.app.retrieval import fuse_rrf


def words(text, **kwargs):
    offsets = [m.span() for m in re.finditer(r"\S+", text)]
    return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


def test_identifier_tokens():
    assert tokenize("V1 parse_obj() V2 model_validate(from_attributes) string_type missing") == [
        "v1", "parse_obj", "v2", "model_validate", "from_attributes", "string_type", "missing"
    ]


def test_rrf_merges_ranks_without_changing_inputs():
    a, b, c = [Result(chunk_id=i, version="v2", section="Models", text=i) for i in "abc"]
    hits = fuse_rrf([a, b], [b, c])
    assert [h.chunk_id for h in hits] == ["b", "a", "c"]
    assert (hits[0].dense_rank, hits[0].bm25_rank) == (2, 1)
    assert hits[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert hits[1].bm25_rank is None and hits[2].dense_rank is None
    assert b.rrf_score is None
    assert fuse_rrf([a], [b], top_k=1)[0].chunk_id == "a"


def test_stable_ids_and_breadcrumbs():
    source = "# Guide\n## Models\n```python\n# comment\n```\n### Fields\nbody"
    first = chunk_document(source, "v2", "migration", words)
    assert first == chunk_document(source, "v2", "migration", words)
    assert [c.chunk_id for c in first] == ["v2_migration_001", "v2_migration_002"]
    assert first[1].text.startswith("v2 | Guide > Models > Fields")
    assert "# comment" in first[0].text


def test_overlap_and_fence_continuation():
    source = "```python\n" + "\n".join(map(str, range(500))) + "\n```"
    chunks = chunk_document(source, "v1", "models", words)
    assert len(chunks) == 3
    for c in chunks:
        assert len(c.text.split()) <= 220
        assert c.text.count("```") == 2
    for left, right in zip(chunks, chunks[1:]):
        assert left.text.splitlines()[-26:-1] == right.text.splitlines()[3:28]
