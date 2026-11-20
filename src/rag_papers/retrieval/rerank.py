"""Optional cross-encoder reranking (ARCHITECTURE §5.9: off unless it earns its place).

`CrossEncoderReranker` scores (original question, "title › section\\ntext") pairs with a
sentence-transformers CrossEncoder at a pinned revision, reorders the candidates, and
records `scores['rerank']` / `ranks['rerank']` while keeping every earlier score and rank.
Raw cross-encoder outputs are logits: comparable within one query only.
"""

from __future__ import annotations

import time

from rag_papers.retrieval.types import Candidate

KNOWN = {  # pinned revisions (Phase 2 benchmark) and the max input length used
    "cross-encoder/ms-marco-MiniLM-L6-v2": "233902d25c44",
    "BAAI/bge-reranker-base": "2cfc18c9415c",
}


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        max_length: int = 512,
        batch_size: int = 16,
    ):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        rev = revision or KNOWN.get(model_name)
        self.model = CrossEncoder(
            model_name,
            revision=_full_revision(model_name, rev),
            max_length=max_length,
            device="cpu",
            trust_remote_code=False,
        )
        self.batch_size = batch_size
        self.last_ms = 0.0

    def rerank(self, query: str, candidates: list[Candidate], k: int) -> list[Candidate]:
        if not candidates:
            return []
        t0 = time.perf_counter()
        pairs = [(query, f"{c.title or ''} › {c.section_path}\n{c.text}") for c in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
        out = []
        for r, i in enumerate(order, 1):
            c = candidates[i]
            c.scores["rerank"] = float(scores[i])
            c.ranks["rerank"] = r
            out.append(c)
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out[:k]


def _full_revision(model_name: str, short: str | None) -> str | None:
    """Expand a short pinned revision to the cached full commit hash (offline-safe)."""
    if not short or len(short) == 40:
        return short
    try:
        from huggingface_hub import scan_cache_dir

        for repo in scan_cache_dir().repos:
            if repo.repo_id == model_name:
                for rev in repo.revisions:
                    if rev.commit_hash.startswith(short):
                        return rev.commit_hash
    except Exception:  # noqa: BLE001 - cache scan unavailable: use the short form
        return short
    return short
