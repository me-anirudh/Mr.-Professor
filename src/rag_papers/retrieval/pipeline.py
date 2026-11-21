"""Retrieval pipeline: query -> filters -> dense + keyword -> fusion -> dedupe -> (rerank)
-> per-paper cap -> top k -> context expansion.

Every stage's ranked list is kept in `RetrievalResult.stages` and every candidate carries
its rank and raw score from each stage (`Candidate.ranks` / `Candidate.scores`), so a
result can always be traced back to the method that found it. Logging records sizes,
timings and decisions, never question or passage text.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import replace

from rag_papers.retrieval import context as ctx
from rag_papers.retrieval.config import RetrievalConfig, load_retrieval_config
from rag_papers.retrieval.dense import DenseRetriever
from rag_papers.retrieval.filters import compile_filters
from rag_papers.retrieval.fusion import cap_per_paper, dedupe, normalized_fuse, rrf_fuse
from rag_papers.retrieval.lexical import BM25Index, BM25Retriever, FTSRetriever
from rag_papers.retrieval.query import QueryProcessor
from rag_papers.retrieval.types import Candidate, Filters, RetrievalResult, ScoredChunk

log = logging.getLogger("rag_papers.retrieval")
HYDRATE_LIMIT = 150


class RetrievalPipeline:
    def __init__(
        self,
        conn,
        cfg: RetrievalConfig | None = None,
        embedder=None,
        bm25_index: BM25Index | None = None,
        reranker=None,
        cache_root=None,
    ):
        self.conn = conn
        self.cfg = cfg or RetrievalConfig()
        self._embedder = embedder
        self._dense: DenseRetriever | None = None
        self._bm25_index = bm25_index
        self._bm25: dict[tuple, BM25Retriever] = {}
        self._fts = FTSRetriever(conn)
        self._rerankers = (
            {} if reranker is None else {getattr(reranker, "name", "custom"): reranker}
        )
        self.cache_root = cache_root

    # -- components (lazy, cached) ------------------------------------------------------
    def dense(self) -> DenseRetriever:
        if self._dense is None:
            if self._embedder is None:
                from rag_papers.index.config import load_embedding_config
                from rag_papers.index.embedder import SentenceTransformerEmbedder
                from rag_papers.retrieval.dense import active_set

                s = active_set(self.conn)
                self._embedder = SentenceTransformerEmbedder(
                    load_embedding_config(
                        model_name=s["model_name"],
                        model_revision=s["model_revision"],
                        dimensions=s["dimensions"],
                    )
                )
            self._dense = DenseRetriever(
                self.conn, self._embedder, self.cfg.ef_search, self.cfg.exact_search_max_files
            )
        return self._dense

    def bm25(self, stemming: bool = True, include_title: bool = True) -> BM25Retriever:
        key = (stemming, include_title)
        if key not in self._bm25:
            idx = self._bm25_index
            if idx is None or (idx.tokenizer.stemming, idx.include_title) != key:
                idx = BM25Index.load_or_build(
                    self.conn,
                    self.cache_root,
                    stemming=stemming,
                    include_title=include_title,
                    log=log.info,
                )
                if self._bm25_index is None:
                    self._bm25_index = idx
            self._bm25[key] = BM25Retriever(self.conn, idx)
        return self._bm25[key]

    def reranker(self, name: str):
        if name not in self._rerankers:
            from rag_papers.retrieval.rerank import CrossEncoderReranker

            self._rerankers[name] = CrossEncoderReranker(name)
        return self._rerankers[name]

    def warm_up(self, cfg: RetrievalConfig | None = None) -> None:
        """Load the components a configuration needs (embedder, BM25 index, reranker)."""
        cfg = cfg or self.cfg
        if "dense" in cfg.retrievers:
            self.dense()
        if "bm25" in cfg.retrievers or cfg.expand_acronyms:
            self.bm25(cfg.bm25_stemming, cfg.bm25_include_title)
        if cfg.rerank_model:
            self.reranker(cfg.rerank_model)

    # -- search ---------------------------------------------------------------------------
    def search(
        self,
        text: str,
        filters: Filters | None = None,
        cfg: RetrievalConfig | None = None,
        **overrides,
    ) -> RetrievalResult:
        cfg = load_retrieval_config(cfg or self.cfg, **overrides)
        self.warm_up(cfg)  # model / index loading is not part of the stage timings
        timings: dict[str, float] = {}
        t_all = t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            timings[name] = round((now - t) * 1000, 2)
            t = now

        acronyms = (
            self.bm25(cfg.bm25_stemming, cfg.bm25_include_title).index.acronyms
            if cfg.expand_acronyms
            else {}
        )
        q = QueryProcessor(self.conn, acronyms, cfg.expand_acronyms, cfg.decompose).process(
            text, filters
        )
        lap("query_processing")
        plan = compile_filters(self.conn, q.filters, cfg.default_exclude_chunk_types)
        lap("filters")

        variants = [q.search, *q.sub_queries]
        weights = list(cfg.weights) if cfg.weights else [1.0] * len(cfg.retrievers)
        lists: list[list[ScoredChunk]] = []
        list_w: list[float] = []
        stages: dict[str, list[ScoredChunk]] = {}
        diag: dict = {
            "intent": q.intent,
            "notes": q.notes,
            "filter_coverage": plan.coverage,
            "matched_papers": None if plan.matched_papers is None else len(plan.matched_papers),
        }
        for name, w in zip(cfg.retrievers, weights, strict=True):
            for vi, v in enumerate(variants):
                label = name if vi == 0 else f"{name}[sub{vi}]"
                if name == "dense":
                    res = self.dense().search(v, cfg.dense_k, plan)
                    diag.setdefault("dense_path", self.dense().last_path)
                    if cfg.min_dense_similarity is not None:
                        res = [s for s in res if s.score >= cfg.min_dense_similarity]
                        res = [replace(s, rank=i) for i, s in enumerate(res, 1)]
                elif name == "bm25":
                    res = self.bm25(cfg.bm25_stemming, cfg.bm25_include_title).search(
                        q.lexical if vi == 0 else v, cfg.lexical_k, plan
                    )
                else:
                    res = self._fts.search(q.lexical if vi == 0 else v, cfg.lexical_k, plan)
                stages[label] = res
                lists.append(res)
                list_w.append(w)
                lap(label)

        if cfg.fusion == "none":
            fused = lists[0]
        elif cfg.fusion == "rrf":
            fused = rrf_fuse(lists, cfg.rrf_k, list_w)
        else:
            fused = normalized_fuse(lists, list_w)
        stages["fused"] = fused
        lap("fusion")

        cands = self._hydrate(fused[:HYDRATE_LIMIT], stages)
        lap("hydrate")
        if cfg.dedupe:
            cands = dedupe(cands)
        lap("dedupe")
        if cfg.rerank_model:
            depth = cfg.rerank_depth
            rr = self.reranker(cfg.rerank_model)
            head = rr.rerank(q.text, cands[:depth], depth)
            cands = head + cands[depth:]
            stages["rerank"] = [
                ScoredChunk(c.chunk_id, c.scores["rerank"], c.ranks["rerank"], "rerank")
                for c in head
            ]
        lap("rerank")
        cands = cap_per_paper(cands, cfg.max_per_paper)
        final = cands[: cfg.k]
        for i, c in enumerate(final, 1):
            c.final_rank = i
        ctx.expand(self.conn, final, cfg.context, cfg.neighbor_window, cfg.context_max_tokens)
        lap("context")

        dense_main = stages.get("dense") or []
        diag["top_dense_similarity"] = round(dense_main[0].score, 4) if dense_main else None
        if "bm25" in cfg.retrievers:
            diag["lexical_coverage"] = round(
                self.bm25(cfg.bm25_stemming, cfg.bm25_include_title).index.coverage(q.lexical), 3
            )
        diag["candidates"] = {k: len(v) for k, v in stages.items()}
        insufficient = not final or (
            diag["top_dense_similarity"] is not None
            and diag["top_dense_similarity"] < cfg.insufficient_dense_below
            and diag.get("lexical_coverage", 0.0) < cfg.insufficient_lexical_coverage_below
        )
        timings["total"] = round((time.perf_counter() - t_all) * 1000, 2)
        log.debug(
            "retrieval q=%s len=%d intent=%s results=%d insufficient=%s timings=%s",
            hashlib.sha256(text.encode()).hexdigest()[:10],
            len(text),
            q.intent,
            len(final),
            insufficient,
            timings,
        )
        return RetrievalResult(q, final, stages, timings, diag, insufficient)

    def _hydrate(
        self, fused: list[ScoredChunk], stages: dict[str, list[ScoredChunk]]
    ) -> list[Candidate]:
        if not fused:
            return []
        ids = [s.chunk_id for s in fused]
        rows = {
            r[0]: r
            for r in self.conn.execute(
                "SELECT c.id, c.arxiv_id, c.file_sha256, c.section_path, s.section_type,"
                " c.chunk_type, c.page_start, c.page_end, c.text, c.parent_chunk_id,"
                " c.ordinal, c.section_id, c.content_sha256"
                " FROM chunks c LEFT JOIN sections s ON s.id = c.section_id"
                " WHERE c.id = ANY(%s)",
                (ids,),
            )
        }
        papers = sorted({r[1] for r in rows.values()})
        meta: dict[str, dict] = {}
        for aid, fld, val in self.conn.execute(
            "SELECT arxiv_id, field, value FROM document_metadata_resolved"
            " WHERE arxiv_id = ANY(%s) AND field IN ('title', 'year', 'authors')",
            (papers,),
        ):
            meta.setdefault(aid, {})[fld] = val
        lookup = {name: {s.chunk_id: s for s in lst} for name, lst in stages.items()}
        out = []
        for s in fused:
            r = rows.get(s.chunk_id)
            if r is None:
                continue
            m = meta.get(r[1], {})
            c = Candidate(
                chunk_id=r[0],
                arxiv_id=r[1],
                file_sha256=r[2],
                title=m.get("title"),
                section_path=r[3],
                section_type=r[4],
                chunk_type=r[5],
                page_start=r[6],
                page_end=r[7],
                text=r[8],
                parent_chunk_id=r[9],
                ordinal=r[10],
                section_id=r[11],
                content_sha256=r[12],
                year=int(m["year"]) if m.get("year") is not None else None,
                authors=tuple(m.get("authors") or ()),
            )
            for name, lk in lookup.items():
                if s.chunk_id in lk:
                    c.scores[name] = lk[s.chunk_id].score
                    c.ranks[name] = lk[s.chunk_id].rank
            out.append(c)
        return out
