"""Semantic retrieval over the active embedding set (pgvector, cosine).

Search path (docs/experiments/VECTOR_INDEX_BENCHMARK.md):
- paper filters selecting <= `exact_search_max_files` files: exact search restricted to
  those files via the `chunk_embeddings_file` index (~1 ms per paper);
- otherwise HNSW with `hnsw.ef_search = max(ef_search, k)`; pgvector 0.6 applies WHERE
  clauses after the index scan, so if a filtered HNSW query returns fewer than k rows the
  query is re-run as an exact search (no silent loss of filtered results).
The query is encoded with the set's query instruction; the embedder is checked against the
active set (model, revision, dimensions) before any search. Scores are cosine similarity
(1 - cosine distance): a ranking signal, not a calibrated relevance probability.
"""

from __future__ import annotations

import numpy as np

from rag_papers.index.embedder import Embedder, ModelMismatchError
from rag_papers.index.inputs import vector_literal
from rag_papers.retrieval.filters import FilterPlan
from rag_papers.retrieval.types import ScoredChunk


def active_set(conn) -> dict:
    row = conn.execute(
        "SELECT id, model_name, model_revision, dimensions, query_instruction"
        " FROM embedding_sets WHERE status = 'active'"
    ).fetchone()
    if row is None:
        raise RuntimeError(
            "no active embedding set; run `python -m rag_papers.index embed --activate`"
        )
    return dict(
        zip(
            ("id", "model_name", "model_revision", "dimensions", "query_instruction"),
            row,
            strict=True,
        )
    )


class DenseRetriever:
    name = "dense"

    def __init__(
        self, conn, embedder: Embedder, ef_search: int = 200, exact_search_max_files: int = 25
    ):
        self.conn = conn
        self.embedder = embedder
        self.set = active_set(conn)
        if (embedder.name, embedder.revision, embedder.dimensions) != (
            self.set["model_name"],
            self.set["model_revision"],
            self.set["dimensions"],
        ):
            raise ModelMismatchError(
                f"embedder {embedder.name}@{embedder.revision} ({embedder.dimensions}-d) does not"
                f" match active set {self.set['id']}: {self.set['model_name']}@"
                f"{self.set['model_revision']} ({self.set['dimensions']}-d)"
            )
        self.ef_search = ef_search
        self.exact_search_max_files = exact_search_max_files
        self.last_path = ""
        self._memo: dict[str, np.ndarray] = {}  # query text -> vector

    def encode(self, text: str) -> np.ndarray:
        vec = self._memo.get(text)
        if vec is None:
            vec = self.embedder.embed([(self.set["query_instruction"] or "") + text])[0]
            if len(self._memo) >= 4096:  # bounded: a long-running process cannot grow it
                self._memo.clear()
            self._memo[text] = vec
        return vec

    def search(
        self, text: str, k: int, plan: FilterPlan, qvec: np.ndarray | None = None
    ) -> list[ScoredChunk]:
        if plan.file_shas is not None and not plan.file_shas:
            self.last_path = "empty_filter"
            return []
        vec = vector_literal(self.encode(text) if qvec is None else qvec)
        d, sid = int(self.set["dimensions"]), int(self.set["id"])
        dist = f"e.embedding::vector({d}) <=> %s::vector({d})"
        sql = (
            f"SELECT e.chunk_id, 1 - ({dist}) AS sim FROM chunk_embeddings e"  # noqa: S608
            " JOIN chunks c ON c.id = e.chunk_id"
            " JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active"
            f" WHERE e.embedding_set_id = {sid} AND {plan.chunk_where}"
        )
        params: list = [vec, *plan.params]
        if plan.file_shas is not None:
            sql += " AND e.file_sha256 = ANY(%s)"
            params.append(plan.file_shas)
        sql += f" ORDER BY {dist} LIMIT %s"
        params += [vec, k]
        exact = plan.file_shas is not None and len(plan.file_shas) <= self.exact_search_max_files
        rows = self._run(sql, params, exact, k)
        self.last_path = "exact_selective" if exact else "hnsw"
        if not exact and len(rows) < k:  # post-filtering dropped rows: recover them exactly
            rows = self._run(sql, params, True, k)
            self.last_path = "hnsw_then_exact_fallback"
        return [ScoredChunk(cid, float(sim), i, self.name) for i, (cid, sim) in enumerate(rows, 1)]

    def _run(self, sql: str, params: list, exact: bool, k: int) -> list[tuple]:
        with self.conn.transaction():
            if exact:
                self.conn.execute("SET LOCAL enable_indexscan = off")  # HNSW is an index scan
            else:
                # pgvector returns at most ef_search rows from an HNSW scan.
                self.conn.execute(f"SET LOCAL hnsw.ef_search = {int(max(self.ef_search, k))}")
            return self.conn.execute(sql, params).fetchall()
