"""Parse the model's free-text answer into status, uncertainty and claims.

The answer is a sequence of text segments, each with the native citations attached to
it. It is split into claim units (sentences and bullet items) by character offsets, and
each unit inherits the citations of every segment it overlaps. Kinds:
- `inference` / `inferred_gap`: sentences the model marked as its own reasoning;
- `conflict`, `stated_gap`: marked sentences (these need citations);
- `evidence`: a cited, unmarked sentence;
- `meta`: an uncited statement about the evidence itself ("the passages do not
  report ...");
- `uncited`: any other uncited, unmarked sentence: a factual claim without support, which
  validation flags.
Headings and short label lines are layout, not claims, and are skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag_papers.generation.llm import LLMResponse, RawCitation

STATUS_RE = re.compile(r"^\s*status:\s*(answered|partial|insufficient)\s*$", re.I)
UNCERTAINTY_RE = re.compile(r"^\s*uncertainty:\s*(.+?)\s*$", re.I)
SENT_END = re.compile(r"(?<=[.!?])\s+(?=[\[(\"'A-Z0-9*])")
BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
MARKERS = {
    "[inference]": "inference",
    "[inferred gap]": "inferred_gap",
    "[conflict]": "conflict",
    "[stated gap]": "stated_gap",
}
META = re.compile(
    r"\b(passages?|evidence|excerpts?|search results?|sources?)\b.*\b(do(es)? not|don't|no |"
    r"not (covered|reported|mentioned|stated|available)|insufficient)",
    re.I,
)


@dataclass
class Claim:
    index: int
    text: str  # as written, marker removed
    kind: str
    citations: list[RawCitation] = field(default_factory=list)


@dataclass
class ParsedAnswer:
    status: str | None
    uncertainty: str | None
    body: str  # answer text shown to users (status / uncertainty lines removed)
    claims: list[Claim]
    format_errors: list[str]
    citation_count: int


def _units(text: str, offset: int) -> list[tuple[int, int]]:
    """Sentence / bullet spans (absolute offsets) within one line."""
    spans = []
    start = 0
    for m in SENT_END.finditer(text):
        spans.append((offset + start, offset + m.start()))
        start = m.end()
    spans.append((offset + start, offset + len(text)))
    return [(a, b) for a, b in spans if text[a - offset : b - offset].strip()]


def parse_answer(resp: LLMResponse) -> ParsedAnswer:
    full = ""
    seg_spans: list[tuple[int, int, list[RawCitation]]] = []
    for s in resp.segments:
        seg_spans.append((len(full), len(full) + len(s.text), s.citations))
        full += s.text
    errors: list[str] = []
    status = uncertainty = None
    lines: list[tuple[int, str]] = []
    pos = 0
    for line in full.split("\n"):
        lines.append((pos, line))
        pos += len(line) + 1
    body_lines: list[tuple[int, str]] = []
    seen_content = False
    for start, line in lines:
        if not line.strip():
            body_lines.append((start, line))
            continue
        if not seen_content:
            seen_content = True
            m = STATUS_RE.match(line)
            if m:
                status = m.group(1).lower()
                continue
            errors.append("missing_status_line")
        m = UNCERTAINTY_RE.match(line)
        if m:
            uncertainty = m.group(1)
            continue
        body_lines.append((start, line))
    if not seen_content:
        errors.append("empty_answer")

    claims: list[Claim] = []
    for start, line in body_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        b = BULLET.match(line)
        lead = b.end() if b else 0
        for a, z in _units(line[lead:], start + lead):
            raw = full[a:z].strip()
            words = raw.split()
            cits = [c for sa, sz, cs in seg_spans if sa < z and sz > a for c in cs]
            if not cits and raw.endswith(":") and len(words) <= 8:
                continue  # label line ("Method:")
            kind = None
            low = raw.lower().lstrip("*_ ")
            text = raw
            for mk, k in MARKERS.items():
                if low.startswith(mk):
                    kind, text = k, raw[raw.lower().index(mk) + len(mk) :].strip(" *_:")
                    break
            if kind is None:
                kind = "evidence" if cits else ("meta" if META.search(raw) else "uncited")
            claims.append(Claim(len(claims), text, kind, cits))
    body = "\n".join(line for _, line in body_lines).strip()
    n_cits = sum(len(c) for _, _, c in seg_spans)
    return ParsedAnswer(status, uncertainty, body, claims, errors, n_cits)
