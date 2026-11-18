"""Structure-aware, hierarchical (parent–child) chunking (ARCHITECTURE.md §8.1).

Units (built per section, in reading order):
- text units: paragraphs, references, footnotes, code, OCR lines; display equations are
  appended to the preceding text unit so formulas stay with the prose that explains them;
- atomic units: tables (+ adjacent caption) and figure/algorithm captions.
Child chunks pack whole text units up to `target_tokens` without crossing a section; a unit
larger than `max_tokens` is split at sentence boundaries with `overlap_sentences` of overlap
(a single over-long sentence is split by words). Parent chunks are section windows of at
most `parent_max_tokens`; every child references the parent containing its first unit.
Tokens are counted with the embedding model's tokenizer (exact w.r.t. its 512 limit).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from rag_papers.ingest.config import ChunkConfig
from rag_papers.ingest.models import Chunk, ExtractedDocument

SKIP_TYPES = {"heading", "margin", "arxiv_stamp", "table_cell", "duplicate", "empty"}
SECTION_CHUNK_TYPE = {
    "front_matter": "front_matter",
    "abstract": "abstract",
    "references": "reference",
    "appendix": "appendix",
    "template": "template",
    "acknowledgments": "body",
    "body": "body",
}
# Boundary = sentence punctuation + whitespace + capital/digit/bracket, unless the
# punctuation ends a common abbreviation (each lookbehind includes the final period).
_ABBREV = "".join(
    f"(?<!{a})"
    for a in (
        r"\be\.g\.",
        r"\bi\.e\.",
        r"\bal\.",
        r"\bvs\.",
        r"\bcf\.",
        r"\bFig\.",
        r"\bFigs\.",
        r"\bEq\.",
        r"\bEqs\.",
        r"\bSec\.",
        r"\bTab\.",
        r"\bApp\.",
        r"\bRef\.",
        r"\bNo\.",
        r"\bDr\.",
        r"\bProf\.",
        r"\bet\.",
        r"\bresp\.",
        r"\bapprox\.",
        r"\bincl\.",
    )
)
SENTENCE_END = re.compile(r"(?<=[.!?])" + _ABBREV + r"\s+(?=[A-Z0-9(\[])")


class TokenCounter:
    """Counts tokens with the embedding model's tokenizer (HF `tokenizers`); falls back to
    an explicit word-based estimate when the tokenizer file is unavailable."""

    def __init__(self, tokenizer_id: str):
        self.name = tokenizer_id
        self._tok = None
        try:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            try:
                path = hf_hub_download(tokenizer_id, "tokenizer.json", local_files_only=True)
            except Exception:  # noqa: BLE001 - not cached yet
                path = hf_hub_download(tokenizer_id, "tokenizer.json")
            self._tok = Tokenizer.from_file(path)
        except Exception:  # noqa: BLE001
            self.name = f"estimate(words*1.35) [{tokenizer_id} unavailable]"

    def __call__(self, text: str) -> int:
        if self._tok is not None:
            return len(self._tok.encode(text, add_special_tokens=False).ids)
        return math.ceil(len(text.split()) * 1.35)


@dataclass
class Unit:
    kind: str  # text | table | caption | ocr
    text: str
    blocks: list[int]  # doc_ordinals
    pages: list[int]
    tokens: int = 0
    meta: dict = field(default_factory=dict)


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_END.split(text) if p.strip()]
    return parts or [text]


def _units_for_section(doc: ExtractedDocument, sec_index: int, count) -> list[Unit]:
    blocks = [
        b
        for b in doc.blocks
        if b.section_index == sec_index and b.block_type not in SKIP_TYPES and b.text
    ]
    units: list[Unit] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.block_type == "table":
            cap = None
            if (
                units
                and units[-1].kind == "caption"
                and units[-1].meta.get("caption_kind") == "table"
                and units[-1].pages[-1] == b.page_number
            ):
                cap = units.pop()
            text = (cap.text + "\n\n" if cap else "") + b.text
            units.append(
                Unit(
                    "table",
                    text,
                    (cap.blocks if cap else []) + [b.doc_ordinal],
                    [b.page_number],
                    meta={"rows": b.metadata.get("rows"), "cols": b.metadata.get("cols")},
                )
            )
        elif b.block_type == "caption":
            kind = b.metadata.get("caption_kind", "figure")
            nxt = blocks[i + 1] if i + 1 < len(blocks) else None
            if (
                kind == "table"
                and nxt is not None
                and nxt.block_type == "table"
                and nxt.page_number == b.page_number
            ):
                units.append(
                    Unit(
                        "caption",
                        b.text,
                        [b.doc_ordinal],
                        [b.page_number],
                        meta={"caption_kind": kind},
                    )
                )  # merged with the table next
            elif (
                kind == "table"
                and units
                and units[-1].kind == "table"
                and units[-1].pages[-1] == b.page_number
                and "\n\n" not in units[-1].text[:300]
            ):
                units[-1].text = b.text + "\n\n" + units[-1].text  # caption below the table
                units[-1].blocks.insert(0, b.doc_ordinal)
            else:
                units.append(
                    Unit(
                        "caption",
                        b.text,
                        [b.doc_ordinal],
                        [b.page_number],
                        meta={"caption_kind": kind},
                    )
                )
        elif b.block_type == "equation" and units and units[-1].kind == "text":
            units[-1].text += "\n" + b.text
            units[-1].blocks.append(b.doc_ordinal)
            units[-1].pages.append(b.page_number)
            units[-1].meta["equations"] = units[-1].meta.get("equations", 0) + 1
        else:
            kind = "ocr" if b.block_type == "ocr_text" else "text"
            if (
                kind == "ocr"
                and units
                and units[-1].kind == "ocr"
                and units[-1].pages[-1] == b.page_number
            ):
                units[-1].text += "\n" + b.text  # OCR lines of one page form one unit
                units[-1].blocks.append(b.doc_ordinal)
            else:
                meta = {"block_type": b.block_type}
                if b.block_type == "equation":
                    meta["equations"] = 1
                units.append(Unit(kind, b.text, [b.doc_ordinal], [b.page_number], meta=meta))
        i += 1
    for u in units:
        u.tokens = count(u.text)
    return units


def pack_words(text: str, limit: int, count) -> list[str]:
    """Greedy word packing with exact token accounting: the BERT pre-tokenizer splits on
    whitespace/punctuation, so per-word counts sum to the text's count. Guarantees every
    piece <= limit (a single word longer than `limit` tokens is cut by characters)."""
    pieces, cur, cur_tokens = [], [], 0
    for word in text.split():
        t = count(word)
        if t > limit:  # pathological token run (e.g. a long hash or URL)
            if cur:
                pieces.append(" ".join(cur))
                cur, cur_tokens = [], 0
            step = max(1, len(word) * limit // t)
            pieces += [word[k : k + step] for k in range(0, len(word), step)]
            continue
        if cur and cur_tokens + t > limit:
            pieces.append(" ".join(cur))
            cur, cur_tokens = [], 0
        cur.append(word)
        cur_tokens += t
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _split_unit(u: Unit, cfg: ChunkConfig, count) -> list[Unit]:
    """Split an over-long text unit at sentence boundaries (with overlap); fall back to
    word windows for a single over-long sentence."""
    if u.kind == "table":
        return _split_table(u, cfg, count)
    sentences = split_sentences(u.text) if u.kind != "ocr" else u.text.split("\n")
    pieces: list[list[str]] = []
    cur: list[str] = []
    for s in sentences:
        if count(s) > cfg.max_tokens:  # pathological sentence: exact word packing
            if cur:
                pieces.append(cur)
                cur = []
            pieces += [[p] for p in pack_words(s, cfg.target_tokens, count)]
            continue
        if cur and count(" ".join(cur + [s])) > cfg.target_tokens:
            pieces.append(cur)
            cur = cur[-cfg.overlap_sentences :] if cfg.overlap_sentences else []
            if cur and count(" ".join(cur + [s])) > cfg.max_tokens:
                cur = []
        cur.append(s)
    if cur:
        pieces.append(cur)
    texts: list[str] = []
    for sents in pieces:  # final guarantee: nothing above max_tokens leaves this function
        text = " ".join(sents)
        texts += (
            [text] if count(text) <= cfg.max_tokens else pack_words(text, cfg.target_tokens, count)
        )
    return [
        Unit(
            u.kind,
            text,
            u.blocks,
            u.pages,
            count(text),
            meta={
                **u.meta,
                "split_part": k + 1,
                "split_parts": len(texts),
                "overlap_sentences": cfg.overlap_sentences if k else 0,
            },
        )
        for k, text in enumerate(texts)
    ]


def _split_table(u: Unit, cfg: ChunkConfig, count) -> list[Unit]:
    """Split a long Markdown table by rows, repeating caption + header in each piece."""
    lines = u.text.split("\n")
    header_end = next((i for i, ln in enumerate(lines) if re.match(r"^\|(?:-+\|)+$", ln)), None)
    if header_end is None:
        return _split_unit(Unit("text", u.text, u.blocks, u.pages, u.tokens, u.meta), cfg, count)
    head, rows = lines[: header_end + 1], lines[header_end + 1 :]
    if count("\n".join(head)) > cfg.max_tokens // 2 or any(
        count("\n".join(head + [r])) > cfg.max_tokens for r in rows
    ):
        # Header or a single row too large to repeat: fall back to exact word packing.
        texts = pack_words(u.text, cfg.target_tokens, count)
        return [
            Unit(
                "table",
                t,
                u.blocks,
                u.pages,
                count(t),
                meta={
                    **u.meta,
                    "split_part": k + 1,
                    "split_parts": len(texts),
                    "table_linearised": True,
                },
            )
            for k, t in enumerate(texts)
        ]
    pieces, cur = [], []
    for r in rows:
        if cur and count("\n".join(head + cur + [r])) > cfg.max_tokens:
            pieces.append(cur)
            cur = []
        cur.append(r)
    if cur:
        pieces.append(cur)
    return [
        Unit(
            "table",
            "\n".join(head + p),
            u.blocks,
            u.pages,
            count("\n".join(head + p)),
            meta={**u.meta, "split_part": k + 1, "split_parts": len(pieces)},
        )
        for k, p in enumerate(pieces)
    ]


def chunk_document(doc: ExtractedDocument, cfg: ChunkConfig, count: TokenCounter) -> dict:
    chunks: list[Chunk] = []
    stats = {"units": 0, "split_units": 0, "hard_word_splits": 0, "merged_small": 0}

    def make(kind, units, sec, parent=None):
        blocks = sorted({b for u in units for b in u.blocks})
        pages = [p for u in units for p in u.pages]
        text = "\n\n".join(u.text for u in units)
        meta = {
            "section_type": sec.section_type,
            "block_ordinals": blocks,
            "unit_kinds": sorted({u.kind for u in units}),
        }
        for key in (
            "split_part",
            "split_parts",
            "overlap_sentences",
            "rows",
            "cols",
            "caption_kind",
        ):
            if len(units) == 1 and key in units[0].meta:
                meta[key] = units[0].meta[key]
        # Blocks only partly contained here (a split piece packed with other units), so a
        # provenance check knows not to expect their full text in this chunk.
        partial = sorted(
            {b for u in units if "split_part" in u.meta for b in u.blocks}
            | {b for u in units for b in u.meta.get("partial_blocks", ())}
        )
        if partial:
            meta["partial_blocks"] = partial
        if any(u.meta.get("equations") for u in units):
            meta["equations"] = sum(u.meta.get("equations", 0) for u in units)
        c = Chunk(
            ordinal=len(chunks),
            chunk_type=kind,
            text=text,
            section_index=sec.index,
            section_path=sec.path or sec.heading,
            page_start=min(pages),
            page_end=max(pages),
            block_start=blocks[0],
            block_end=blocks[-1],
            token_count=count(text),
            parent_ordinal=parent,
            metadata=meta,
        )
        chunks.append(c)
        return c.ordinal

    for sec in doc.sections:
        units = _units_for_section(doc, sec.index, count)
        if not units:
            continue
        stats["units"] += len(units)
        expanded: list[Unit] = []
        for u in units:
            if u.tokens > cfg.max_tokens:
                parts = _split_unit(u, cfg, count)
                stats["split_units"] += 1
                stats["hard_word_splits"] += sum(1 for p in parts if p.tokens > cfg.max_tokens)
                expanded += parts
            else:
                expanded.append(u)
        # Parent windows over the section's units.
        windows: list[list[Unit]] = [[]]
        for u in expanded:
            if (
                windows[-1]
                and sum(x.tokens for x in windows[-1]) + u.tokens > cfg.parent_max_tokens
            ):
                windows.append([])
            windows[-1].append(u)
        base_type = SECTION_CHUNK_TYPE.get(sec.section_type, "body")

        def flush(group: list[Unit], kind: str, section, parent_ord: int) -> None:
            if group:
                make(kind, list(group), section, parent_ord)
                group.clear()

        for window in windows:
            parent = make("parent", window, sec)
            group: list[Unit] = []
            for u in window:
                if u.kind in {"table", "caption", "ocr"}:
                    flush(group, base_type, sec, parent)
                    kind = {"table": "table", "ocr": "ocr_text"}.get(u.kind)
                    if u.kind == "caption":
                        kind = (
                            "algorithm"
                            if u.meta.get("caption_kind") in {"algorithm", "listing"}
                            else "figure_caption"
                        )
                    make(kind, [u], sec, parent)
                    continue
                if group and sum(x.tokens for x in group) + u.tokens > cfg.target_tokens:
                    flush(group, base_type, sec, parent)
                group.append(u)
            # Merge a too-small trailing group into the previous sibling text chunk.
            if (
                group
                and sum(x.tokens for x in group) < cfg.min_tokens
                and chunks
                and chunks[-1].chunk_type == base_type
                and chunks[-1].parent_ordinal == parent
                and chunks[-1].token_count + sum(x.tokens for x in group) <= cfg.max_tokens
            ):
                prev = chunks.pop()
                prev_units = [
                    Unit(
                        "text",
                        prev.text,
                        prev.metadata["block_ordinals"],
                        [prev.page_start, prev.page_end],
                        prev.token_count,
                        # Keep what make() derived for the popped chunk.
                        meta={
                            k: prev.metadata[k]
                            for k in ("partial_blocks", "equations")
                            if k in prev.metadata
                        },
                    )
                ]
                make(base_type, prev_units + list(group), sec, parent)
                group.clear()
                stats["merged_small"] += 1
            flush(group, base_type, sec, parent)
    doc.chunks = chunks
    sizes = [c.token_count for c in chunks if c.chunk_type != "parent"]
    stats.update(
        {
            "chunks": len(sizes),
            "parents": sum(c.chunk_type == "parent" for c in chunks),
            "tokens_mean": round(sum(sizes) / len(sizes), 1) if sizes else 0,
            "tokens_max": max(sizes, default=0),
            "over_max": sum(s > cfg.max_tokens for s in sizes),
            "tokenizer": count.name,
        }
    )
    return stats
