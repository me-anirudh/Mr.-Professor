"""End-to-end generation evaluation on the real corpus.

    HF_HUB_OFFLINE=1 python scripts/evaluate_generation.py run --llm extractive
    HF_HUB_OFFLINE=1 python scripts/evaluate_generation.py run --llm anthropic --confirm-cost
    python scripts/evaluate_generation.py report   # -> docs/experiments/GENERATION_EVALUATION.md

Questions: `eval/generation/questions_v1.jsonl` (29: single- and multi-paper, exact
findings, methodology, comparisons, limitations, ambiguous concepts, out-of-scope,
summaries, gaps, a filtered question and a two-turn follow-up). Relevant papers come from
the retrieval dev set (evidence-based, not human-labelled).

Measured (model-independent, structural):
- status per category; abstention on out-of-scope questions;
- citations: count, validator acceptance, and an independent database re-check of each
  shown citation (chunk exists, quoted text is in the chunk, pages inside the chunk's
  pages and, for block precision, a page of its source blocks; source id paper and
  version match the stored file);
- claims: support distribution (lexical heuristic), uncited claims, grounded answers;
- cited-paper coverage: share of questions whose citations include a relevant paper;
- latency per stage and token usage (Claude only).
The extractive offline stand-in measures the pipeline, not answer quality. A Claude run
costs money (about 29 requests); it needs `--confirm-cost` and credentials.
Per-question outputs: DATA_DIR/eval/generation/<llm>/ (git-ignored); summary:
docs/experiments/generation_evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict

from rag_papers.config import REPO_ROOT, load_service_settings, load_settings
from rag_papers.db.connection import connect
from rag_papers.generation.evidence import norm

QUESTIONS = REPO_ROOT / "eval" / "generation" / "questions_v1.jsonl"
SUMMARY = REPO_ROOT / "docs" / "experiments" / "generation_evaluation.json"
ANSWERED = ("answered", "partial")
REPORT = REPO_ROOT / "docs" / "experiments" / "GENERATION_EVALUATION.md"


def recheck(conn, cit: dict) -> list[str]:
    """Independent database check of one shown citation (not the validator's code path)."""
    problems = []
    rows = conn.execute(
        "SELECT c.id, c.arxiv_id, c.page_start, c.page_end, c.text, c.file_sha256,"
        " c.metadata -> 'block_ordinals', f.ingested_version, f.is_active"
        " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256 WHERE c.id = ANY(%s)",
        (cit["chunk_ids"],),
    ).fetchall()
    if len(rows) != len(cit["chunk_ids"]):
        return ["chunk_missing"]
    if any(r[1] != cit["arxiv_id"] for r in rows):
        problems.append("paper_mismatch")
    if not all(r[8] for r in rows):
        problems.append("inactive_file")
    if norm(cit["cited_text"]) not in norm(" ".join(r[4] for r in rows)):
        problems.append("text_not_in_chunks")
    if not (
        min(r[2] for r in rows) <= cit["page_start"] <= cit["page_end"] <= max(r[3] for r in rows)
    ):
        problems.append("pages_outside_chunks")
    if cit["page_precision"] == "block":
        pages = set()
        for r in rows:
            if r[6]:
                pages |= {
                    p[0]
                    for p in conn.execute(
                        "SELECT page_number FROM blocks WHERE file_sha256 = %s"
                        " AND doc_ordinal = ANY(%s)",
                        (r[5], list(r[6])),
                    )
                }
        if not {cit["page_start"], cit["page_end"]} <= pages:
            problems.append("pages_not_block_pages")
    aid_ver, _, chunk = cit["source_id"].removeprefix("arxiv:").partition("#chunk=")
    aid, _, ver = aid_ver.partition("v")
    if aid != cit["arxiv_id"] or (ver and int(ver) != rows[0][7]):
        problems.append("source_id_mismatch")
    if not chunk.isdigit():
        problems.append("source_id_malformed")
    return problems


def cmd_run(a) -> int:
    from rag_papers.generation.llm import AnthropicLLM, ExtractiveLLM
    from rag_papers.generation.orchestrator import GenerationConfig, ResearchAssistant
    from rag_papers.retrieval.pipeline import RetrievalPipeline
    from rag_papers.retrieval.types import Filters

    qs = [json.loads(x) for x in QUESTIONS.read_text("utf-8").splitlines() if x.strip()]
    if a.limit:
        qs = qs[: a.limit]
    settings, svc = load_settings(), load_service_settings()
    if a.llm == "anthropic":
        llm = AnthropicLLM(svc.generation_model, repo_root=REPO_ROOT)
        if not llm.available():
            print("no Anthropic credentials configured (ANTHROPIC_API_KEY or `ant auth login`)")
            return 2
        if not a.confirm_cost:
            print(
                f"{len(qs)} questions will call {svc.generation_model}; rerun with --confirm-cost"
            )
            return 2
    else:
        llm = ExtractiveLLM()
    conn = connect(svc.database_url)
    conn.autocommit = True
    out_dir = settings.data_dir / "eval" / "generation" / a.llm
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with conn:
        pipe = RetrievalPipeline(conn, cache_root=settings.data_dir / "retrieval" / "bm25")
        pipe.warm_up()
        cfg = GenerationConfig(model=svc.generation_model, effort=svc.generation_effort)
        asst = ResearchAssistant(conn, pipe, llm, cfg)
        convs: dict[str, str] = {}
        for q in qs:
            cid = None
            if q.get("conversation"):
                cid = convs.setdefault(q["conversation"], asst.store.create("eval"))
            flt = Filters(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in q["filters"].items()}
            )
            ans = asst.ask(
                q["question"],
                task=q["task"],
                paper_ids=tuple(q["paper_ids"]),
                filters=flt,
                conversation_id=cid,
            )
            d = ans.model_dump()
            rechecks = {c["citation_id"]: recheck(conn, c) for c in d["citations"]}
            rel = set(q["relevant_papers"])
            cited = {c["arxiv_id"] for c in d["citations"]}
            results.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "expect": q["expect"],
                    "status": ans.status,
                    "warnings": ans.warnings,
                    "n_evidence": len(ans.evidence),
                    "evidence_papers": sorted({e.arxiv_id for e in ans.evidence}),
                    "n_citations": len(ans.citations),
                    "citation_recheck_failures": {k: v for k, v in rechecks.items() if v},
                    "validation": d["validation"],
                    "claims": Counter(c["kind"] + ":" + c["support"] for c in d["claims"]),
                    "relevant_cited": bool(rel & cited) if rel else None,
                    "relevant_retrieved": bool(rel & {e.arxiv_id for e in ans.evidence})
                    if rel
                    else None,
                    "timings_ms": ans.timings_ms,
                    "usage": ans.generation.get("usage"),
                    "rewrite": ans.generation.get("rewrite"),
                }
            )
            (out_dir / f"{q['id']}.json").write_text(json.dumps(d, indent=1), "utf-8")
            print(
                f"{q['id']:42} {ans.status:12} cit={len(ans.citations):2} warn={ans.warnings}",
                flush=True,
            )
    summary = json.loads(SUMMARY.read_text("utf-8")) if SUMMARY.exists() else {}
    summary[a.llm] = summarise(results, llm.name)
    SUMMARY.write_text(json.dumps(summary, indent=1) + "\n", "utf-8")
    (out_dir / "_results.json").write_text(json.dumps(results, indent=1, default=dict), "utf-8")
    print(json.dumps(summary[a.llm]["overall"], indent=1))
    return 0


def summarise(results: list[dict], llm_name: str) -> dict:
    by = defaultdict(list)
    for r in results:
        by[r["category"]].append(r)
    cits = sum(r["n_citations"] for r in results)
    v = [r["validation"] for r in results if r["validation"]]
    claims = Counter()
    for r in results:
        claims.update(r["claims"])
    oos = [r for r in results if r["expect"] == "insufficient"]
    ins = [r for r in results if r["expect"] != "insufficient"]
    rel = [r for r in results if r["relevant_cited"] is not None]
    tot = [r["timings_ms"]["total"] for r in results]
    gen = [r["timings_ms"].get("generation") for r in results if r["timings_ms"].get("generation")]
    usage = [r["usage"] or {} for r in results]
    overall = {
        "llm": llm_name,
        "questions": len(results),
        "status": dict(Counter(r["status"] for r in results)),
        "out_of_scope_abstained": f"{sum(r['status'] == 'insufficient' for r in oos)}/{len(oos)}",
        "in_scope_answered_or_partial": f"{sum(r['status'] in ANSWERED for r in ins)}/{len(ins)}",
        "citations_shown": cits,
        "citations_rejected_by_validator": sum(len(x["invalid_citations"]) for x in v),
        "citations_failing_db_recheck": sum(len(r["citation_recheck_failures"]) for r in results),
        "claims": dict(sorted(claims.items())),
        "grounded_answers": f"{sum(bool(x['grounded']) for x in v)}/{len(v)}",
        "relevant_paper_retrieved": f"{sum(bool(r['relevant_retrieved']) for r in rel)}/{len(rel)}",
        "relevant_paper_cited": f"{sum(bool(r['relevant_cited']) for r in rel)}/{len(rel)}",
        "latency_ms_p50": round(statistics.median(tot), 1),
        "latency_ms_max": max(tot),
        "generation_ms_p50": round(statistics.median(gen), 1) if gen else None,
        "input_tokens_total": sum(u.get("input_tokens", 0) for u in usage),
        "output_tokens_total": sum(u.get("output_tokens", 0) for u in usage),
    }
    per_cat = {
        c: {
            "n": len(rs),
            "status": dict(Counter(r["status"] for r in rs)),
            "citations": sum(r["n_citations"] for r in rs),
            "relevant_cited": sum(bool(r["relevant_cited"]) for r in rs),
        }
        for c, rs in sorted(by.items())
    }
    return {"overall": overall, "per_category": per_cat}


def cmd_report(_a) -> int:
    s = json.loads(SUMMARY.read_text("utf-8"))
    L = [
        "# Generation Evaluation (Phase 6)",
        "",
        "> Generated by `python scripts/evaluate_generation.py report` from "
        "`generation_evaluation.json`. Questions: `eval/generation/questions_v1.jsonl`.",
        "",
        "Structural, model-independent checks of the end-to-end pipeline on the real corpus "
        "(212 papers). `extractive-offline` is a deterministic stand-in that quotes the "
        "best-overlapping passages: it measures retrieval, context construction, citation "
        "mapping and validation, **not answer quality**. Claim support is a lexical "
        "heuristic, not entailment.",
    ]
    for name, r in s.items():
        o = r["overall"]
        L += ["", f"## {name} (`{o['llm']}`)", "", "| Measure | Value |", "|---|---|"]
        L += [f"| {k} | {v} |" for k, v in o.items() if k != "llm"]
        L += [
            "",
            "| Category | n | status | citations | relevant paper cited |",
            "|---|---|---|---|---|",
        ]
        for c, x in r["per_category"].items():
            L.append(
                f"| {c} | {x['n']} | {x['status']} | {x['citations']} | {x['relevant_cited']} |"
            )
    REPORT.write_text("\n".join(L) + "\n", "utf-8")
    print(f"wrote {REPORT}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--llm", choices=["extractive", "anthropic"], default="extractive")
    r.add_argument("--limit", type=int)
    r.add_argument("--confirm-cost", action="store_true")
    r.set_defaults(fn=cmd_run)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
