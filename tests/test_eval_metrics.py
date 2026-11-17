from __future__ import annotations

import pytest

from rag_papers.evaluation import metrics as m


def test_recall_and_reciprocal_rank() -> None:
    ranking = ["a", "b", "c", "d"]
    assert m.recall_at_k(ranking, {"c"}, 2) == 0.0
    assert m.recall_at_k(ranking, {"c"}, 3) == 1.0
    assert m.recall_at_k(ranking, {"a", "d"}, 2) == 0.5
    assert m.reciprocal_rank(ranking, {"c"}) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(ranking, {"d"}, k=3) == 0.0
    assert m.first_relevant_rank(ranking, {"z"}) is None
    with pytest.raises(ValueError):
        m.recall_at_k(ranking, set(), 1)


def test_rrf_combines_and_is_deterministic() -> None:
    bm25 = ["a", "b", "c"]
    dense = ["c", "a", "d"]
    fused = m.rrf([bm25, dense], k=60)
    assert fused[0] == "a"  # ranks 1 and 2 beat c's ranks 3 and 1
    assert set(fused) == {"a", "b", "c", "d"}
    assert fused == m.rrf([bm25, dense], k=60)
    assert m.rrf([["x", "y"], ["y", "x"]]) == ["x", "y"]  # exact tie -> best rank, then id


def test_dedupe_and_summarize() -> None:
    assert m.dedupe_preserving_order(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]
    s = m.summarize(
        [
            {"ranking": ["a", "b"], "relevant": {"a"}},
            {"ranking": ["b", "a"], "relevant": {"a"}},
        ]
    )
    assert s == {"queries": 2, "recall@1": 0.5, "recall@5": 1.0, "recall@10": 1.0, "mrr@10": 0.75}
    assert m.summarize([]) == {"queries": 0}
