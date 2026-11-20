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
    # Excluded by default (ARCHITECTURE §8.1): bibliography, appendices, checklists.
    default_exclude_chunk_types: tuple[str, ...] = ("reference", "appendix", "template")
    min_dense_similarity: float | None = None  # drop dense hits below (uncalibrated!)
    ef_search: int = 200  # docs/experiments/VECTOR_INDEX_BENCHMARK.md
    exact_search_max_files: int = 25  # paper filters this selective use exact search
    dedupe: bool = True
    max_per_paper: int | None = None  # None = no cap
    rerank_model: str | None = None  # None = no reranking (default)
    rerank_depth: int = 30
    context: str = "neighbors"  # none | neighbors | parent
    neighbor_window: int = 1
    context_max_tokens: int = 1200  # per result
    expand_acronyms: bool = False
    decompose: bool = False
    bm25_stemming: bool = True
    # Insufficient-evidence heuristic (calibrated on the dev set; not a probability).
    insufficient_dense_below: float = 0.0
    insufficient_lexical_coverage_below: float = 0.0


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
