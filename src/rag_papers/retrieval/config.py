"""Retrieval configuration. Defaults are set from docs/experiments/RETRIEVAL_EVALUATION.md;
every value can be overridden per call or from the CLI."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace


@dataclass(frozen=True)
class RetrievalConfig:
    k: int = 10  # final results
    dense_k: int = 50  # candidates from vector search
    lexical_k: int = 50  # candidates from keyword search
    retrievers: tuple[str, ...] = ("dense", "bm25")  # any of dense, bm25, fts
    fusion: str = "rrf"  # rrf | normalized | none (single retriever)
    rrf_k: int = 60
    weights: tuple[float, ...] = ()  # per retriever, () = equal
    # Excluded by default: bibliography and checklists. Appendices are kept (they hold
    # experimental detail; dev MRR 0.951 -> 0.959, RETRIEVAL_EVALUATION.md).
    default_exclude_chunk_types: tuple[str, ...] = ("reference", "template")
    min_dense_similarity: float | None = None  # drop dense hits below (uncalibrated!)
    ef_search: int = 200  # docs/experiments/VECTOR_INDEX_BENCHMARK.md
    exact_search_max_files: int = 25  # paper filters this selective use exact search
    dedupe: bool = True
    max_per_paper: int | None = 2  # dev recall@10 0.759 -> 0.869; None/0 = no cap
    rerank_model: str | None = None  # None = no reranking (rerankers lowered dev MRR)
    rerank_depth: int = 30
    context: str = "neighbors"  # none | neighbors | parent
    neighbor_window: int = 1
    context_max_tokens: int = 1200  # per result
    expand_acronyms: bool = False
    decompose: bool = False
    bm25_stemming: bool = True
    bm25_include_title: bool = True  # index 'title section-path' with each chunk
    # Insufficient-evidence heuristic: flag when BOTH signals are low. Calibrated on the
    # dev set (2/4 out-of-scope flagged, 0/86 in-scope, 0/424 silver); not a probability.
    insufficient_dense_below: float = 0.62
    insufficient_lexical_coverage_below: float = 0.8


def load_retrieval_config(base: RetrievalConfig | None = None, **overrides) -> RetrievalConfig:
    cfg = base or RetrievalConfig()
    known = {f.name for f in fields(cfg)}
    values = {k: v for k, v in overrides.items() if v is not None}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown retrieval setting(s): {sorted(unknown)}")
    cfg = replace(cfg, **values)
    bad = set(cfg.retrievers) - {"dense", "bm25", "fts"}
    if bad or not cfg.retrievers:
        raise ValueError(f"retrievers must be a non-empty subset of dense/bm25/fts: {bad}")
    if cfg.fusion not in ("rrf", "normalized", "none"):
        raise ValueError("fusion must be rrf, normalized or none")
    if cfg.fusion == "none" and len(cfg.retrievers) != 1:
        raise ValueError("fusion 'none' needs exactly one retriever")
    if cfg.weights and len(cfg.weights) != len(cfg.retrievers):
        raise ValueError("weights must match retrievers")
    if cfg.context not in ("none", "neighbors", "parent"):
        raise ValueError("context must be none, neighbors or parent")
    if min(cfg.k, cfg.dense_k, cfg.lexical_k, cfg.rrf_k, cfg.ef_search) < 1:
        raise ValueError("k, dense_k, lexical_k, rrf_k and ef_search must be >= 1")
    return cfg
