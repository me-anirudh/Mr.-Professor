"""Ranking metrics and rank fusion (pure functions, no I/O).

Conventions: a *ranking* is a list of item ids, best first. `relevant` is a set of ids.
Ranks are 1-based.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def first_relevant_rank(ranking: Sequence[str], relevant: set[str]) -> int | None:
    for i, item in enumerate(ranking, start=1):
        if item in relevant:
            return i
    return None


def recall_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("relevant set is empty")
    return len(set(ranking[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranking: Sequence[str], relevant: set[str], k: int | None = None) -> float:
    r = first_relevant_rank(ranking[:k] if k else ranking, relevant)
    return 1.0 / r if r else 0.0


def dedupe_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = sum 1 / (k + rank_i(d)).

    Ties are broken by the item's best rank in any input, then by id, for determinism.
    """
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best[item] = min(best.get(item, rank), rank)
    return sorted(scores, key=lambda d: (-scores[d], best[d], d))


def summarize(per_query: list[dict], ks: Sequence[int] = (1, 5, 10)) -> dict:
    """Aggregate per-query results of the form {"ranking": [...], "relevant": {...}}."""
    n = len(per_query)
    if n == 0:
        return {"queries": 0}
    out: dict = {"queries": n}
    for k in ks:
        out[f"recall@{k}"] = round(
            sum(recall_at_k(q["ranking"], q["relevant"], k) for q in per_query) / n, 4
        )
    out["mrr@10"] = round(
        sum(reciprocal_rank(q["ranking"], q["relevant"], 10) for q in per_query) / n, 4
    )
    return out
