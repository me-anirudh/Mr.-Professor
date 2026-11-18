"""Read-only provenance audit of the stored chunks (active document files only).

For every child chunk it checks that:
  - every referenced block exists, is not an excluded type (margin, stamp, empty, duplicate)
    and belongs to the chunk's section;
  - page_start / page_end and block_start / block_end match the referenced blocks;
  - every referenced block's normalised text is in the chunk, unless the block is listed in
    metadata.partial_blocks (a split piece);
  - the parent chunk exists, is a parent, and has the same section;
  - token_count <= the configured max_tokens.
It also counts bare page numbers left in non-margin blocks near the top/bottom edge.

    python scripts/audit_chunk_provenance.py            # exit 1 if any check fails
"""

from __future__ import annotations

import sys
from collections import Counter

from rag_papers.config import load_service_settings
from rag_papers.db.connection import connect
from rag_papers.ingest.classify import PAGE_NUMBER
from rag_papers.ingest.config import ChunkConfig

EXCLUDED = {"margin", "arxiv_stamp", "empty", "duplicate"}


def main() -> int:
    max_tokens = ChunkConfig().max_tokens
    issues: Counter[str] = Counter()
    examples: dict[str, str] = {}
    with connect(load_service_settings().database_url) as conn:
        files = [
            r[0]
            for r in conn.execute("SELECT sha256 FROM document_files WHERE is_active ORDER BY 1")
        ]
        n_children = 0
        for sha in files:
            blocks = {
                o: (t, ty, p, s)
                for o, t, ty, p, s in conn.execute(
                    "SELECT doc_ordinal, text, block_type, page_number, section_id"
                    " FROM blocks WHERE file_sha256 = %s",
                    (sha,),
                )
            }
            chunks = conn.execute(
                "SELECT id, arxiv_id, chunk_type, section_id, parent_chunk_id, text, page_start,"
                " page_end, block_start, block_end, token_count, metadata"
                " FROM chunks WHERE file_sha256 = %s",
                (sha,),
            ).fetchall()
            parents = {c[0]: c for c in chunks if c[2] == "parent"}
            for cid, aid, ctype, sec, parent, text, p0, p1, b0, b1, tokens, meta in chunks:
                if ctype == "parent":
                    continue
                n_children += 1

                def bad(code: str, detail: str, aid=aid, cid=cid) -> None:
                    issues[code] += 1
                    examples.setdefault(code, f"{aid} chunk {cid}: {detail}")

                ords = meta.get("block_ordinals", [])
                partial = set(meta.get("partial_blocks", []))
                refs = [blocks.get(o) for o in ords]
                if not ords or any(r is None for r in refs):
                    bad("missing_block", str(ords)[:80])
                    continue
                if any(r[1] in EXCLUDED for r in refs):
                    bad("excluded_block_referenced", str([r[1] for r in refs]))
                if {r[3] for r in refs} != {sec}:
                    bad("section_mismatch", f"chunk section {sec}")
                if (p0, p1) != (min(r[2] for r in refs), max(r[2] for r in refs)):
                    bad("page_mismatch", f"{p0}-{p1}")
                if (b0, b1) != (min(ords), max(ords)):
                    bad("block_range_mismatch", f"{b0}-{b1}")
                for o, r in zip(ords, refs, strict=True):
                    if o not in partial and r[0] not in text:
                        bad("block_text_not_in_chunk", f"block {o}")
                        break
                pc = parents.get(parent)
                if pc is None or pc[3] != sec:
                    bad("parent_mismatch", f"parent {parent}")
                if tokens > max_tokens:
                    bad("over_max_tokens", str(tokens))
        near_edge_numbers = conn.execute(
            "SELECT b.block_type, b.raw_text FROM blocks b"
            " JOIN document_files f ON f.sha256 = b.file_sha256 AND f.is_active"
            " JOIN pages p ON p.file_sha256 = b.file_sha256 AND p.page_number = b.page_number"
            " WHERE b.block_type NOT IN ('margin', 'empty', 'duplicate', 'arxiv_stamp')"
            " AND b.bbox IS NOT NULL AND length(b.raw_text) <= 12"
            " AND (b.bbox[4] < 0.12 * p.height OR b.bbox[2] > 0.88 * p.height)"
        ).fetchall()
        leftover = Counter(ty for ty, t in near_edge_numbers if PAGE_NUMBER.match(t.strip()))
    print(f"files: {len(files)}  child chunks: {n_children}")
    # Text blocks must have none; numbers inside OCR text or detected tables are reported
    # (known limitation) but do not fail the audit.
    print(f"bare page numbers left near page edges, by block type: {dict(leftover)}")
    text_leftover = leftover["paragraph"] + leftover["reference"]
    if not issues:
        print("provenance: all checks passed")
    for code, n in sorted(issues.items()):
        print(f"  {code}: {n}  e.g. {examples[code]}")
    return 1 if issues or text_leftover else 0


if __name__ == "__main__":
    sys.exit(main())
