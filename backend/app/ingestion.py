"""Markdown sections and source-preserving WordPiece windows."""
import re
from bisect import bisect_left

from .models import Chunk

FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
HEADING = re.compile(r"^(#{1,6})\s+(.+)")
LIMIT = 220
OVERLAP = 25


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


def sections(markdown, title):
    markdown = re.sub(r"\A---\n.*?\n---\n", "", markdown, count=1, flags=re.S)
    headings = {1: title}
    lines, blocks = [], []
    opener = None
    length = 0
    for line in markdown.splitlines(keepends=True):
        heading = HEADING.match(line)
        fence = FENCE.match(line)
        if opener:
            if line.strip() == opener:
                blocks.append((start, length + len(line)))
                opener = None
        elif fence:
            opener, start = fence[1], length
        elif heading:
            if lines:
                yield " > ".join(headings.values()), "".join(lines), blocks
            level = len(heading[1])
            headings = {n: h for n, h in headings.items() if n < level}
            headings[level] = heading[2].strip()
            lines, blocks, length = [], [], 0
            continue
        lines.append(line)
        length += len(line)
    if lines:
        yield " > ".join(headings.values()), "".join(lines), blocks


def windows(body, blocks, prefix, tokenizer):
    def size(text):
        return len(tokenizer(text, verbose=False)["input_ids"])

    budget = LIMIT - size(prefix)
    if budget <= OVERLAP:
        raise ValueError(f"Heading too long: {prefix}")
    offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    positions = [a for a, _ in offsets] + [len(body)]
    fences = []
    for a, b in blocks:
        opening = body[a:b].splitlines()[0].strip()
        fences.append((bisect_left(positions, a), bisect_left(positions, b),
                       opening, FENCE.match(opening)[1]))

    def render(start, end):
        fragment = body[positions[start]:positions[end]].strip()
        for left, right, opening, marker in fences:
            if left < start < right:
                fragment = opening + "\n" + fragment
            if left < end < right:
                fragment += "\n" + marker
        return prefix + fragment

    start = 0
    while start < len(offsets):
        end = min(start + budget, len(offsets))
        while True:
            text = render(start, end)
            excess = size(text) - LIMIT
            if excess <= 0:
                break
            end -= excess
        if end < len(offsets):
            # Start a new window before an example if it fits there with overlap.
            for left, right, _, _ in fences:
                if (start + OVERLAP < left < end < right
                        and size(render(left - OVERLAP, right)) <= LIMIT):
                    end = left
                    break
            # Prefer line breaks, without cutting back into a complete example.
            for i in range(end, max(start + OVERLAP, end - 40), -1):
                if any(left < i < right <= end for left, right, _, _ in fences):
                    break
                if "\n" in body[offsets[i - 1][1]:positions[i]]:
                    end = i
                    break
            text = render(start, end)
        if size(text) > LIMIT or (end < len(offsets) and end <= start + OVERLAP):
            raise ValueError(f"Cannot fit window: {prefix}")
        yield text
        if end == len(offsets):
            break
        start = end - OVERLAP
        # Never start partway through a closing Markdown delimiter.
        for left, right, _, marker in fences:
            if right - len(marker) <= start < right:
                start = right


def chunk_document(markdown, version, stem, tokenizer):
    chunks = []
    for section, body, blocks in sections(markdown, stem.replace("_", " ").title()):
        prefix = f"{version} | {section}\n\n"
        for text in windows(body, blocks, prefix, tokenizer):
            chunks.append(Chunk(chunk_id=f"{version}_{stem}_{len(chunks)+1:03d}",
                                version=version, section=section, text=text))
    return chunks
