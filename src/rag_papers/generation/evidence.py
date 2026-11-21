"""Context construction: retrieved candidates -> evidence units for the LLM.

Each evidence unit is one retrieved result with its expanded context (Phase 5
`Candidate.context`: the hit plus neighbouring child chunks of the same section). It gets
- a stable reference id within the answer (`E1`, `E2`, ... in final-rank order) and a
  stable source id that maps back to stored records:
  `arxiv:<id>v<file version>#chunk=<hit chunk id>` (`arxiv:<id>#chunk=<id>` when the PDF
  carried no version stamp);
- citable passages: the context's chunks split at paragraph boundaries (long paragraphs at
  sentence boundaries). Each passage keeps its chunk id and page range. Pages come from the
  parser, never from chunk positions: a paragraph that matches one of the chunk's source
  blocks (`chunks.metadata.block_ordinals` -> `blocks.page_number`) gets that block's page
  (`page_precision = "block"`); otherwise it gets the chunk's page range
  (`page_precision = "chunk"`).
Redundancy: identical texts were already collapsed by retrieval; here a result whose
context chunks are all already included is dropped, and overlapping contexts keep only
their new chunks. The total size is bounded by `max_tokens` (stored chunk token counts).
Missing metadata is reported per unit (`missing`), never filled in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag_papers.retrieval.types import Candidate

PARA_SPLIT = re.compile(r"\n\s*\n")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'])")
MAX_PASSAGE_CHARS = 700  # longer paragraphs are split at sentence boundaries


def norm(text: str) -> str:
    return " ".join(text.split())


@dataclass
class Passage:
    text: str
    chunk_id: int
    page_start: int
    page_end: int
    page_precision: str  # "block" | "chunk"


@dataclass
class Evidence:
    ref_id: str
    source_id: str
    arxiv_id: str
    file_sha256: str
    version: int | None
    title: str
    authors: tuple[str, ...]
    year: int | None
    doi: str | None
    section_path: str
    section_type: str | None
    chunk_type: str
    hit_chunk_id: int
    chunk_ids: list[int]
    passages: list[Passage]
    tokens: int
    retrieval: dict  # final_rank, ranks, scores per stage
    missing: list[str] = field(default_factory=list)

    @property
    def page_start(self) -> int:
        return min(p.page_start for p in self.passages)

    @property
    def page_end(self) -> int:
        return max(p.page_end for p in self.passages)

    def pages_label(self) -> str:
        a, b = self.page_start, self.page_end
        return f"p. {a}" if a == b else f"pp. {a}-{b}"

    def search_result_block(self) -> dict:
        """The Messages API `search_result` block for this unit (citations enabled)."""
        return {
            "type": "search_result",
            "source": self.source_id,
            "title": f"[{self.ref_id}] {self.title} | {self.section_path} ({self.pages_label()})",
            "content": [{"type": "text", "text": p.text} for p in self.passages],
            "citations": {"enabled": True},
        }


def _split_paragraph(text: str) -> list[str]:
    if len(text) <= MAX_PASSAGE_CHARS:
        return [text]
    out, cur = [], ""
    for s in SENT_SPLIT.split(text):
        if cur and len(cur) + len(s) + 1 > MAX_PASSAGE_CHARS:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}" if cur else s
    if cur:
        out.append(cur)
    return out


def _passages(row: dict, blocks: dict[int, tuple[int, str]]) -> list[Passage]:
    """Split one chunk into citable passages with page provenance."""
    ordinals = list(row["metadata"].get("block_ordinals") or [])
    out: list[Passage] = []
    bi = 0
    for para in PARA_SPLIT.split(row["text"]):
        para = para.strip()
        if not para:
            continue
        np_ = norm(para)
        page = None
        # source blocks appear in order; partial blocks may be cut at either end
        for j in range(bi, len(ordinals)):
            b = blocks.get(ordinals[j])
            if b is None:
                continue
            bt = norm(b[1])
            if bt and (bt == np_ or np_ in bt or bt in np_):
                page, bi = b[0], j + 1
                break
        valid = page is not None and row["page_start"] <= page <= row["page_end"]
        for piece in _split_paragraph(para):
            out.append(
                Passage(
                    text=piece,
                    chunk_id=row["id"],
                    page_start=page if valid else row["page_start"],
                    page_end=page if valid else row["page_end"],
                    page_precision="block" if valid else "chunk",
                )
            )
    return out


def _source_id(arxiv_id: str, version: int | None, chunk_id: int) -> str:
    v = f"v{version}" if version else ""
    return f"arxiv:{arxiv_id}{v}#chunk={chunk_id}"


def build_evidence(conn, candidates: list[Candidate], max_tokens: int = 12000) -> list[Evidence]:
    """Turn ranked candidates into evidence units, in rank order, within a token budget."""
    if not candidates:
        return []
    plan: list[tuple[Candidate, list[int]]] = []
    used: set[int] = set()
    for c in candidates:
        ids = list((c.context or {}).get("chunk_ids") or [c.chunk_id])
        if c.chunk_id not in ids:
            ids.insert(0, c.chunk_id)
        new = [i for i in ids if i not in used]
        if c.chunk_id in used or not new:
            continue  # its hit is already shown inside another unit's context
        plan.append((c, new))
        used.update(new)
    all_ids = sorted(used)
    rows = {
        r[0]: dict(
            zip(
                (
                    "id",
                    "text",
                    "page_start",
                    "page_end",
                    "token_count",
                    "metadata",
                    "sha",
                    "ordinal",
                ),
                r,
                strict=True,
            )
        )
        for r in conn.execute(
            "SELECT id, text, page_start, page_end, token_count, metadata, file_sha256,"
            " ordinal FROM chunks WHERE id = ANY(%s)",
            (all_ids,),
        )
    }
    want: dict[str, set[int]] = {}
    for r in rows.values():
        want.setdefault(r["sha"], set()).update(r["metadata"].get("block_ordinals") or [])
    blocks: dict[str, dict[int, tuple[int, str]]] = {}
    for sha, ords in want.items():
        if ords:
            blocks[sha] = {
                o: (p, t)
                for o, p, t in conn.execute(
                    "SELECT doc_ordinal, page_number, text FROM blocks"
                    " WHERE file_sha256 = %s AND doc_ordinal = ANY(%s)",
                    (sha, sorted(ords)),
                )
            }
    papers = sorted({c.arxiv_id for c, _ in plan})
    meta: dict[str, dict] = {}
    for aid, fld, val in conn.execute(
        "SELECT arxiv_id, field, value FROM document_metadata_resolved"
        " WHERE arxiv_id = ANY(%s) AND field IN ('title', 'authors', 'year', 'doi')",
        (papers,),
    ):
        meta.setdefault(aid, {})[fld] = val
    versions = dict(
        conn.execute(
            "SELECT sha256, ingested_version FROM document_files WHERE sha256 = ANY(%s)",
            (sorted({c.file_sha256 for c, _ in plan}),),
        ).fetchall()
    )

    out: list[Evidence] = []
    total = 0
    for c, ids in plan:
        chunk_rows = [rows[i] for i in ids if i in rows]
        if not chunk_rows:
            continue
        # keep the hit first in the budget: drop context chunks before dropping the hit
        tokens = sum(r["token_count"] for r in chunk_rows)
        if out and total + tokens > max_tokens:
            hit = [r for r in chunk_rows if r["id"] == c.chunk_id]
            tokens = sum(r["token_count"] for r in hit)
            if not hit or total + tokens > max_tokens:
                break
            chunk_rows = hit
        chunk_rows.sort(key=lambda r: r["ordinal"])  # document order
        passages = [p for r in chunk_rows for p in _passages(r, blocks.get(r["sha"], {}))]
        if not passages:
            continue
        m = meta.get(c.arxiv_id, {})
        missing = [f for f in ("title", "authors", "year", "doi") if not m.get(f)]
        version = versions.get(c.file_sha256)
        if version is None:
            missing.append("file_version")
        total += tokens
        out.append(
            Evidence(
                ref_id=f"E{len(out) + 1}",
                source_id=_source_id(c.arxiv_id, version, c.chunk_id),
                arxiv_id=c.arxiv_id,
                file_sha256=c.file_sha256,
                version=version,
                title=m.get("title") or f"Untitled (arXiv:{c.arxiv_id})",
                authors=tuple(m.get("authors") or ()),
                year=int(m["year"]) if m.get("year") is not None else None,
                doi=m.get("doi") or None,
                section_path=c.section_path,
                section_type=c.section_type,
                chunk_type=c.chunk_type,
                hit_chunk_id=c.chunk_id,
                chunk_ids=[r["id"] for r in chunk_rows],
                passages=passages,
                tokens=tokens,
                retrieval={"final_rank": c.final_rank, "ranks": c.ranks, "scores": c.scores},
                missing=missing,
            )
        )
    return out
