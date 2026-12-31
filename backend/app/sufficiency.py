"""Local evidence checks. Confidence is a heuristic score, not a probability."""
import math
import re

from pydantic import BaseModel

from .ingestion import tokenize
from .models import Result


class Signals(BaseModel):
    identifiers: list[str]
    versions: list[str]
    clauses: list[list[str]]


class Decision(BaseModel):
    sufficient: bool
    reason: str
    missing_signals: list[str]
    confidence: float


API = re.compile(
    r"\b(?:[A-Za-z]\w*_\w+|[A-Za-z]\w*(?=\s*\()|[A-Z][a-z]+[A-Z]\w*|"
    r"Optional|Union|Field|Any|None|Annotated|Literal|Strict|"
    r"missing|frozen|strict|pattern|regex|extra|alias|validator)\b|(?<=@)\w+"
)
STOP = set("what which how does why with from when this that will still should after "
           "give results error type using both into instead setting model pydantic "
           "have enabled enable value predict same raise raises input field their occurs receives replacement".split())


def extract(query: str) -> Signals:
    identifiers = sorted(set(API.findall(query)))
    versions = sorted(set(re.findall(r"\bv\d+(?:\.\d+)*\b", query.lower())))
    clauses = []
    for part in re.split(r"(?i)\b(?:and|also|then)\b|[?;]|\.\s+", query):
        terms = sorted({w for w in tokenize(part) if len(w) >= 4 and w not in STOP})
        if clauses and len(terms) == 1 and not API.search(part):
            # A trailing verb phrase ("and is omitted") modifies its subject.
            # Keep independent API names and substantive clauses separate.
            if re.match(r"(?i)\s*(?:is|was|are|were|be)\b", part):
                clauses[-1] = sorted(set(clauses[-1] + terms))
                continue
        if terms:
            clauses.append(terms)
    return Signals(identifiers=identifiers, versions=versions, clauses=clauses)


def evaluate(signals: Signals, hits: list[Result]) -> Decision:
    # MS MARCO returns raw logits. Scale by temperature 2 for a soft threshold.
    # A gap boosts confidence, but never compensates for absent identifiers.
    scores = [h.rerank_score for h in hits if h.rerank_score is not None]
    top = scores[0] if scores else -100
    gap = max(0, top - scores[2]) if len(scores) >= 3 else 0
    strength = 1 / (1 + math.exp(-max(-60, min(60, top / 2))))
    score = 0.85 * strength + 0.15 * math.tanh(gap / 3)
    missing = []
    if score < 0.45:
        missing.append("weak reranker evidence")
    words = set(tokenize(" ".join(h.text for h in hits)))
    absent = [i for i in signals.identifiers if i.casefold() not in words]
    missing.extend("identifier:" + i for i in absent)
    for version in signals.versions:
        if not any(h.version == version or re.search(
                rf"(?<!\w){re.escape(version)}(?!\w|\.\d)", h.text, re.I) for h in hits):
            missing.append("version:" + version)
    covered = 0
    for clause in signals.clauses:
        matches = words.intersection(clause)
        if len(matches) < math.ceil(0.35 * len(clause)):
            missing.append("clause:" + " ".join(clause))
        else:
            covered += 1
    checks = len(signals.identifiers) + len(signals.versions) + len(signals.clauses)
    failed = len(absent) + sum(x.startswith("version:") for x in missing)
    failed += len(signals.clauses) - covered
    confidence = score * (1 - failed / max(1, checks))
    return Decision(sufficient=not missing, missing_signals=missing,
                    reason="Missing evidence for " + ", ".join(missing) if missing
                    else "Reranker, identifiers, versions and clauses passed",
                    confidence=round(confidence, 4))
