"""Text normalisation (DR-7). Raw text is never modified; results go to `Block.text` and
`PageInfo.clean_text`.

Deliberately NOT NFKC: compatibility folding would rewrite mathematical notation
(ℝ→R, x²→x2, ½→1/2). Instead: targeted character fixes + NFC.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from rag_papers.ingest.models import ExtractedDocument

EXCLUDED_TYPES = {"margin", "arxiv_stamp", "table_cell", "duplicate", "empty"}
LINE_TYPES = {"equation", "code", "table"}  # keep line structure

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
SPACES = re.compile("[  -   　]")
INVISIBLE = re.compile("[­​-‍⁠﻿]")
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Spacing accents (as emitted by LaTeX font encodings) -> combining marks.
ACCENTS = {"´": "́", "`": "̀", "¨": "̈", "˜": "̃", "ˆ": "̂", "ˇ": "̌", "˚": "̊"}
DETACHED = re.compile("([A-Za-z])\\s?([´`¨˜ˆˇ˚])\\s?([A-Za-z])")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*[A-Za-z]")
HYPHEN_END = re.compile(r"([A-Za-z]+)-$")
LOWER_START = re.compile(r"^([a-z][A-Za-z]*)")


def normalize_chars(text: str, stats: Counter | None = None) -> str:
    stats = stats if stats is not None else Counter()
    for lig, rep in LIGATURES.items():
        if lig in text:
            stats["ligatures"] += text.count(lig)
            text = text.replace(lig, rep)
    text, n = DETACHED.subn(lambda m: m.group(1) + m.group(3) + ACCENTS[m.group(2)], text)
    stats["detached_diacritics"] += n
    text, n = INVISIBLE.subn("", text)
    stats["invisible_chars"] += n
    text, n = CONTROL.subn("", text)
    stats["control_chars"] += n
    text = SPACES.sub(" ", text)
    return unicodedata.normalize("NFC", text)


def build_vocabulary(doc: ExtractedDocument) -> Counter:
    """Word forms that occur *inside* lines (never split by a line break) in this document;
    used to decide whether a line-end hyphen is typographic or part of the word."""
    vocab: Counter[str] = Counter()
    for b in doc.blocks:
        for line in b.raw_text.splitlines():
            words = WORD.findall(line)
            if line.rstrip().endswith("-") and words:
                words = words[:-1]
            vocab.update(w.lower() for w in words)
    return vocab


def _keep_hyphen(out: str, line: str, vocab: Counter) -> bool:
    """Decide whether a line-final hyphen belongs to the word, using the document's own
    unbroken word forms. Compares whole tokens so 'state-of-' + 'the-art' stays intact."""
    head_tok = out.rsplit(None, 1)[-1].strip("([{\"'").lower()  # e.g. 'state-of-'
    tail_tok = line.split(None, 1)[0].rstrip(".,;:)]}\"'").lower()  # e.g. 'the-art'
    kept = head_tok + tail_tok  # 'state-of-the-art'
    dropped = head_tok[:-1] + tail_tok  # 'state-ofthe-art'
    if vocab.get(kept, 0) or vocab.get(dropped, 0):
        return vocab.get(kept, 0) > vocab.get(dropped, 0)
    head = HYPHEN_END.search(out).group(1).lower()
    tail = LOWER_START.match(line).group(1).lower()
    if vocab.get(head + tail, 0) or vocab.get(f"{head}-{tail}", 0):
        return vocab.get(f"{head}-{tail}", 0) > vocab.get(head + tail, 0)
    return "-" in head_tok[:-1]  # already a compound ('state-of-') -> keep; else typographic


def join_lines(lines: list[str], vocab: Counter, stats: Counter) -> str:
    out = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if not out:
            out = line
            continue
        m_end = HYPHEN_END.search(out)
        m_start = LOWER_START.match(line)
        if m_end and m_start:
            if _keep_hyphen(out, line, vocab):
                out = out + line  # real compound split at its hyphen: keep it
                stats["hyphen_kept"] += 1
            else:
                out = out[:-1] + line  # typographic hyphenation: drop it
                stats["dehyphenated"] += 1
        else:
            out = out + " " + line
    return re.sub(r"[ \t]+", " ", out).strip()


def normalize_document(doc: ExtractedDocument) -> dict:
    stats: Counter[str] = Counter()
    vocab = build_vocabulary(doc)
    for b in doc.blocks:
        if b.block_type in EXCLUDED_TYPES:
            b.text = ""
            continue
        text = normalize_chars(b.raw_text, stats)
        if b.block_type in LINE_TYPES:
            b.text = "\n".join(
                re.sub(r"[ \t]+", " ", ln).rstrip() for ln in text.splitlines() if ln.strip()
            )
        else:
            b.text = join_lines(text.splitlines(), vocab, stats)
        if not b.text:
            b.block_type = "empty"
    by_page: dict[int, list[str]] = {}
    for b in doc.blocks:
        if b.text:
            by_page.setdefault(b.page_number, []).append(b.text)
    for p in doc.pages:
        p.clean_text = "\n\n".join(by_page.get(p.page_number, []))
    return dict(stats)
