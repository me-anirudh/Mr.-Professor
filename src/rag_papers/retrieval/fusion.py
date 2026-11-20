"""Rank fusion and result de-duplication.

`rrf_fuse`: weighted Reciprocal Rank Fusion, score = sum_i w_i / (k + rank_i). It uses only
ranks, so cosine similarities and BM25 scores (different, uncalibrated scales) are never
added directly. `normalized_fuse`: per-list min-max normalisation of raw scores over the
returned candidates, then a weighted sum: evaluated as the alternative. Both are
deterministic (ties: best single-list rank, then chunk id).
"""

from __future__ import annotations

from collections.abc import Sequence

from rag_papers.retrieval.types import Candidate, ScoredChunk


def _weights(n: int, weights: Sequence[float]) -> list[float]:
    return list(weights) if weights else [1.0] * n


def _finish(scores: dict[int, float], best: dict[int, int], method: str) -> list[ScoredChunk]:
    order = sorted(scores, key=lambda c: (-scores[c], best[c], c))
    return [ScoredChunk(c, scores[c], i, method) for i, c in enumerate(order, 1)]


def rrf_fuse(
    rankings: Sequence[list[ScoredChunk]], k: int = 60, weights: Sequence[float] = ()
) -> list[ScoredChunk]:
    w = _weights(len(rankings), weights)
    scores: dict[int, float] = {}
    best: dict[int, int] = {}
    for wi, ranking in zip(w, rankings, strict=True):
        for sc in ranking:
            scores[sc.chunk_id] = scores.get(sc.chunk_id, 0.0) + wi / (k + sc.rank)
            best[sc.chunk_id] = min(best.get(sc.chunk_id, sc.rank), sc.rank)
    return _finish(scores, best, "rrf")


def normalized_fuse(
    rankings: Sequence[list[ScoredChunk]], weights: Sequence[float] = ()
) -> list[ScoredChunk]:
    w = _weights(len(rankings), weights)
    scores: dict[int, float] = {}
    best: dict[int, int] = {}
    for wi, ranking in zip(w, rankings, strict=True):
        if not ranking:
            continue
        hi = max(s.score for s in ranking)
        lo = min(s.score for s in ranking)
        span = hi - lo
        for sc in ranking:
            norm = (sc.score - lo) / span if span > 0 else 1.0
            scores[sc.chunk_id] = scores.get(sc.chunk_id, 0.0) + wi * norm
            best[sc.chunk_id] = min(best.get(sc.chunk_id, sc.rank), sc.rank)
    return _finish(scores, best, "normalized")


def dedupe(candidates: list[Candidate]) -> list[Candidate]:
    """Collapse chunks with identical text (59 groups of repeated boilerplate in the corpus):
    the best-ranked copy is kept and records the collapsed chunk ids."""
    kept: dict[str, Candidate] = {}
    out: list[Candidate] = []
    for c in candidates:
        key = c.content_sha256 or str(c.chunk_id)
        if key in kept:
            kept[key].duplicates.append(c.chunk_id)
            continue
        kept[key] = c
        out.append(c)
    return out


def cap_per_paper(candidates: list[Candidate], cap: int | None) -> list[Candidate]:
    if not cap:
        return candidates
    seen: dict[str, int] = {}
    out = []
    for c in candidates:
        seen[c.arxiv_id] = seen.get(c.arxiv_id, 0) + 1
        if seen[c.arxiv_id] <= cap:
            out.append(c)
    return out
