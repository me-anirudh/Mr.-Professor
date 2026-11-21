"""Retrieval plans for the research capabilities.

Every capability is the same pipeline (retrieve -> evidence -> generate -> validate) with
a task instruction (`prompts.TASKS`) and a retrieval plan: one or more retrieval calls
whose results are merged round-robin (so each paper or aspect is represented), with
duplicate chunks removed and ranks reassigned. Plans:
- `qa`: the question, default settings.
- `synthesis`: the question, more results (per-paper cap kept, for breadth).
- `methodology` / `findings`: the question, one call per named paper if papers are given.
- `limitations`: as above, plus a call restricted to sections titled "limitation".
- `summary` (exactly one paper): four aspect queries within the paper (overview from the
  abstract section, method, results, limitations), no per-paper cap.
- `comparison`: one call per named paper (>= 2); without papers, the question with
  "A vs B" decomposition.
- `gaps`: the question, a limitations / future-work query, and limitation sections.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from rag_papers.retrieval.types import Candidate, Filters

SUMMARY_ASPECTS = [
    ("overview", "main contribution problem and approach", {"section_types": ("abstract",)}),
    ("method", "method approach training setup", {}),
    ("results", "experiments results findings evaluation", {}),
    ("limitations", "limitations future work", {}),
]


class TaskError(ValueError):
    pass


@dataclass
class RetrievalCall:
    label: str
    query: str
    filters: Filters
    overrides: dict = field(default_factory=dict)


def plan(
    task: str, question: str, paper_ids: tuple[str, ...], filters: Filters | None, k: int
) -> list[RetrievalCall]:
    base = filters or Filters()
    if base.arxiv_ids and paper_ids:
        paper_ids = tuple(p for p in paper_ids if p in base.arxiv_ids)
        if not paper_ids:
            raise TaskError("paper_ids and filters.arxiv_ids do not overlap")

    def per_paper(q: str, n_each: int) -> list[RetrievalCall]:
        return [
            RetrievalCall(
                f"paper:{p}",
                q,
                replace(base, arxiv_ids=(p,)),
                {"k": n_each, "max_per_paper": 0},
            )
            for p in paper_ids
        ]

    if task == "summary":
        if len(paper_ids) != 1:
            raise TaskError("summary needs exactly one paper id")
        p = paper_ids[0]
        calls = []
        for label, q, extra in SUMMARY_ASPECTS:
            f = replace(base, arxiv_ids=(p,), **extra)
            calls.append(RetrievalCall(label, q, f, {"k": max(3, k // 4), "max_per_paper": 0}))
        if question:
            calls.insert(
                0,
                RetrievalCall(
                    "question",
                    question,
                    replace(base, arxiv_ids=(p,)),
                    {"k": max(3, k // 4), "max_per_paper": 0},
                ),
            )
        return calls
    if task == "comparison":
        if len(paper_ids) == 1:
            raise TaskError("comparison needs at least two paper ids (or none)")
        if paper_ids:
            return per_paper(question, max(3, k // len(paper_ids)))
        return [RetrievalCall("question", question, base, {"k": k, "decompose": True})]
    if task in ("methodology", "findings", "limitations") and paper_ids:
        calls = per_paper(question, max(3, k // len(paper_ids)))
    elif task == "synthesis":
        calls = [RetrievalCall("question", question, base, {"k": k})]
    elif task == "gaps":
        calls = [
            RetrievalCall("question", question, base, {"k": k}),
            RetrievalCall(
                "future_work",
                f"{question} limitations future work open problems",
                base,
                {"k": max(3, k // 2)},
            ),
        ]
    else:
        f = replace(base, arxiv_ids=paper_ids) if paper_ids else base
        calls = [RetrievalCall("question", question, f, {"k": k})]
    if task in ("limitations", "gaps"):
        f = replace(base, arxiv_ids=paper_ids) if paper_ids else base
        calls.append(
            RetrievalCall(
                "limitation_sections",
                question,
                replace(f, section_path="limitation"),
                {"k": max(3, k // 3)},
            )
        )
    return calls


def merge(lists: list[list[Candidate]], k: int) -> list[Candidate]:
    """Round-robin over the calls' ranked lists; first occurrence of a chunk wins."""
    out: list[Candidate] = []
    seen: set[int] = set()
    i = 0
    while len(out) < k and any(i < len(lst) for lst in lists):
        for lst in lists:
            if i < len(lst) and lst[i].chunk_id not in seen and len(out) < k:
                seen.add(lst[i].chunk_id)
                out.append(lst[i])
        i += 1
    for r, c in enumerate(out, 1):
        c.final_rank = r
    return out
