"""Citation and claim validation.

Structural checks, deterministic, on every citation:
1. `type` is `search_result_location` (a citation to supplied evidence);
2. `search_result_index` names an evidence unit that was sent;
3. `source`, when present, equals that unit's source id;
4. the block range `[start, end)` lies inside that unit's passages;
5. `cited_text` (whitespace-normalised) equals or is contained in the concatenated text of
   those passages;
6. database: every cited chunk exists, belongs to the same paper and to an active file,
   and the cited pages lie within the chunk's pages and the file's page count.
A citation failing any check is not shown; the claim records it as `invalid_citation`.

Support, per claim (heuristic, not entailment): the share of the claim's content terms
(research tokenizer with stemming; cited paper-title terms excluded) found in the cited
passages, and whether every number in the claim appears in them. `supported` needs a
share >= 0.5 and no missing numbers; `weak` a share >= 0.25; otherwise `unsupported`.
A claim is never counted supported merely because it carries a citation, and
paraphrases with few shared words can be under-rated. Entailment-level judging (does
the passage support the claim) belongs to the offline evaluation (ARCHITECTURE §10).
"""

from __future__ import annotations

import re

from rag_papers.generation.answer import ParsedAnswer
from rag_papers.generation.evidence import Evidence, norm
from rag_papers.generation.schema import CitationOut, ClaimOut, InvalidCitation, ValidationSummary
from rag_papers.retrieval.lexical import Tokenizer

NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?%?")
SUPPORTED, WEAK = 0.5, 0.25
_tok = Tokenizer(stemming=True)


def _terms(text: str) -> set[str]:
    return set(_tok(text))


def _numbers(text: str) -> set[str]:
    return {n.rstrip("%").replace(",", "") for n in NUM.findall(text)}


def check_chunks(conn, evidence: list[Evidence]) -> dict[int, dict]:
    ids = sorted({p.chunk_id for e in evidence for p in e.passages})
    if not ids:
        return {}
    return {
        r[0]: {
            "arxiv_id": r[1],
            "page_start": r[2],
            "page_end": r[3],
            "page_count": r[4],
            "active": r[5],
        }
        for r in conn.execute(
            "SELECT c.id, c.arxiv_id, c.page_start, c.page_end, f.page_count, f.is_active"
            " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256"
            " WHERE c.id = ANY(%s)",
            (ids,),
        )
    }


def validate(
    conn, parsed: ParsedAnswer, evidence: list[Evidence]
) -> tuple[list[ClaimOut], list[CitationOut], ValidationSummary]:
    db = check_chunks(conn, evidence)
    citations: dict[tuple, CitationOut] = {}
    invalid: list[InvalidCitation] = []
    claims_out: list[ClaimOut] = []
    total = valid = 0
    for cl in parsed.claims:
        cids: list[str] = []
        cited_texts: list[str] = []
        title_terms: set[str] = set()
        had_invalid = False
        for c in cl.citations:
            total += 1
            problems = _check(c, evidence, db)
            if problems:
                had_invalid = True
                invalid.append(
                    InvalidCitation(
                        claim_index=cl.index, problems=problems, cited_text=c.cited_text[:500]
                    )
                )
                continue
            valid += 1
            ev = evidence[c.search_result_index]
            key = (c.search_result_index, c.start_block_index, c.end_block_index)
            if key not in citations:
                ps = ev.passages[c.start_block_index : c.end_block_index]
                citations[key] = CitationOut(
                    citation_id=f"C{len(citations) + 1}",
                    evidence_id=ev.ref_id,
                    source_id=ev.source_id,
                    arxiv_id=ev.arxiv_id,
                    title=ev.title,
                    authors=list(ev.authors),
                    year=ev.year,
                    doi=ev.doi,
                    version=ev.version,
                    section=ev.section_path,
                    page_start=min(p.page_start for p in ps),
                    page_end=max(p.page_end for p in ps),
                    page_precision="block"
                    if all(p.page_precision == "block" for p in ps)
                    else "chunk",
                    chunk_ids=sorted({p.chunk_id for p in ps}),
                    cited_text=" ".join(p.text for p in ps),
                    links={
                        "arxiv": f"https://arxiv.org/abs/{ev.arxiv_id}"
                        + (f"v{ev.version}" if ev.version else "")
                    },
                )
            cit = citations[key]
            if cit.citation_id not in cids:
                cids.append(cit.citation_id)
            cited_texts.append(cit.cited_text)
            title_terms |= _terms(ev.title)
        claims_out.append(_support(cl, cids, cited_texts, title_terms, had_invalid))
    counts = {k: 0 for k in ("supported", "weak", "unsupported", "uncited", "inference")}
    for c in claims_out:
        if c.kind in ("inference", "inferred_gap"):
            counts["inference"] += 1
        elif c.kind == "uncited":
            counts["uncited"] += 1
        elif c.support in ("supported", "weak", "unsupported"):
            counts[c.support] += 1
        elif c.support == "invalid_citation":
            counts["unsupported"] += 1
    fmt_ok = not parsed.format_errors
    summary = ValidationSummary(
        format_ok=fmt_ok,
        format_errors=parsed.format_errors,
        citations_total=total,
        citations_valid=valid,
        invalid_citations=invalid,
        claims_total=len(claims_out),
        **counts,
        grounded=fmt_ok
        and counts["supported"] >= 1
        and not invalid
        and counts["uncited"] == 0
        and counts["unsupported"] == 0,
    )
    return claims_out, list(citations.values()), summary


def _check(c, evidence: list[Evidence], db: dict[int, dict]) -> list[str]:
    if c.type != "search_result_location":
        return [f"unsupported_citation_type:{c.type}"]
    if not 0 <= c.search_result_index < len(evidence):
        return ["unknown_evidence_index"]
    ev = evidence[c.search_result_index]
    problems = []
    if c.source is not None and c.source != ev.source_id:
        problems.append("source_mismatch")
    if not 0 <= c.start_block_index < c.end_block_index <= len(ev.passages):
        return [*problems, "block_range_out_of_bounds"]
    ps = ev.passages[c.start_block_index : c.end_block_index]
    cited = norm(c.cited_text)
    joined = norm(" ".join(p.text for p in ps))
    if not cited or cited not in joined:
        problems.append("cited_text_mismatch")
    for p in ps:
        row = db.get(p.chunk_id)
        if row is None:
            problems.append(f"chunk_missing:{p.chunk_id}")
            continue
        if row["arxiv_id"] != ev.arxiv_id:
            problems.append(f"chunk_paper_mismatch:{p.chunk_id}")
        if not row["active"]:
            problems.append(f"chunk_inactive_file:{p.chunk_id}")
        if not (
            1 <= p.page_start <= p.page_end
            and row["page_start"] <= p.page_start
            and p.page_end <= row["page_end"]
            and (row["page_count"] is None or p.page_end <= row["page_count"])
        ):
            problems.append(f"page_out_of_range:{p.chunk_id}")
    return problems


def _support(cl, cids, cited_texts, title_terms, had_invalid) -> ClaimOut:
    base = {"index": cl.index, "text": cl.text, "kind": cl.kind, "citation_ids": cids}
    if cl.kind in ("inference", "inferred_gap", "meta"):
        return ClaimOut(**base, support="not_checked")
    if not cids:
        support = "invalid_citation" if had_invalid else "not_checked"
        return ClaimOut(**base, support=support)
    claim_terms = _terms(cl.text) - title_terms
    cited = " ".join(cited_texts)
    if not claim_terms:
        score = 1.0
    else:
        score = len(claim_terms & _terms(cited)) / len(claim_terms)
    missing = sorted(_numbers(cl.text) - _numbers(cited) - _numbers(" ".join(title_terms)))
    if score >= SUPPORTED and not missing:
        support = "supported"
    elif score >= WEAK:
        support = "weak"
    else:
        support = "unsupported"
    return ClaimOut(**base, support=support, support_score=round(score, 3), missing_numbers=missing)
