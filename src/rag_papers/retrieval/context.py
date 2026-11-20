"""Context expansion for final results (ARCHITECTURE §8.2 step 5).

Strategies:
- `neighbors` (default): the hit plus adjacent child chunks of the *same section* (by
  ordinal), added nearest-first, alternating before/after, while the token budget allows.
  Paragraphs split across chunks and a claim's surrounding sentences come back together;
  the expansion never crosses a section boundary or returns a whole paper.
- `parent`: the parent chunk (the section window of up to 1,500 tokens) if it fits the
  budget, else falls back to `neighbors`.
- `none`.
The hit's own rank, scores and text are unchanged; expansion is attached as
`Candidate.context` with its chunk ids, page range and token count, plus `shared_with`
(other results whose expansion overlaps) so a downstream context builder can merge them.
"""

from __future__ import annotations

from rag_papers.retrieval.types import Candidate


def expand(
    conn,
    candidates: list[Candidate],
    strategy: str = "neighbors",
    window: int = 1,
    max_tokens: int = 1200,
) -> None:
    if strategy == "none" or not candidates:
        return
    for c in candidates:
        ctx = None
        if strategy == "parent" and c.parent_chunk_id:
            row = conn.execute(
                "SELECT id, text, token_count, page_start, page_end FROM chunks WHERE id = %s",
                (c.parent_chunk_id,),
            ).fetchone()
            if row and row[2] <= max_tokens:
                ctx = {
                    "strategy": "parent",
                    "chunk_ids": [row[0]],
                    "text": row[1],
                    "tokens": row[2],
                    "pages": [row[3], row[4]],
                }
        if ctx is None:
            ctx = _neighbors(conn, c, window, max_tokens)
        c.context = ctx
    covered = {c.chunk_id: set(c.context["chunk_ids"]) for c in candidates if c.context}
    for c in candidates:
        if c.context:
            mine = covered[c.chunk_id]
            c.context["shared_with"] = [
                o for o, ids in covered.items() if o != c.chunk_id and ids & mine
            ]


def _neighbors(conn, c: Candidate, window: int, max_tokens: int) -> dict:
    # Ordinals are document-wide and parent chunks sit between children, so adjacency is
    # by position among the section's child chunks, not by ordinal arithmetic.
    rows = conn.execute(
        "SELECT id, ordinal, text, token_count, page_start, page_end FROM chunks"
        " WHERE file_sha256 = %s AND section_id IS NOT DISTINCT FROM %s"
        " AND chunk_type <> 'parent' ORDER BY ordinal",
        (c.file_sha256, c.section_id),
    ).fetchall()
    pos = next((i for i, r in enumerate(rows) if r[0] == c.chunk_id), None)
    if pos is None:
        return {
            "strategy": "hit_only",
            "chunk_ids": [c.chunk_id],
            "text": c.text,
            "tokens": 0,
            "pages": [c.page_start, c.page_end],
        }
    chosen, tokens = {pos}, rows[pos][3]
    for step in range(1, window + 1):
        for j in (pos - step, pos + step):
            if 0 <= j < len(rows) and tokens + rows[j][3] <= max_tokens:
                chosen.add(j)
                tokens += rows[j][3]
    picked = [rows[j] for j in sorted(chosen)]
    return {
        "strategy": "neighbors" if len(picked) > 1 else "hit_only",
        "chunk_ids": [r[0] for r in picked],
        "text": "\n\n".join(r[2] for r in picked),
        "tokens": tokens,
        "pages": [min(r[4] for r in picked), max(r[5] for r in picked)],
    }
