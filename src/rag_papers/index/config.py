"""Embedding configuration.

Identity fields (model, pinned revision, dimensions, distance, normalisation, pooling, max
input tokens, input template, query instruction) define an embedding set: their hash is
`embedding_sets.config_hash`, so changing any of them creates a new set instead of mixing
vectors into an existing one. Runtime fields (batch size, retries, threads, HNSW query
settings) do not change the vectors and are not part of the identity.

Model facts verified for Phase 4 (cached revision + model card, 2026-11-18):
BAAI/bge-small-en-v1.5 @ 5c38ec7c405e: BERT, 384-d, max 512 positions, CLS pooling,
built-in L2 normalisation (cosine == dot product), lower-cased WordPiece tokenizer, MIT
licence; queries take the instruction prefix below, passages take none.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace

from rag_papers.config import DEFAULT_EMBEDDING_DIMENSIONS, DEFAULT_EMBEDDING_MODEL

BGE_SMALL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
INPUT_TEMPLATE = "title_path_text/v1"  # see inputs.build_input

IDENTITY_FIELDS = (
    "model_name",
    "model_revision",
    "dimensions",
    "distance",
    "normalized",
    "pooling",
    "max_input_tokens",
    "input_template",
    "query_instruction",
)


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = DEFAULT_EMBEDDING_MODEL
    model_revision: str = BGE_SMALL_REVISION
    dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
    distance: str = "cosine"
    normalized: bool = True
    pooling: str = "cls"
    max_input_tokens: int = 512
    input_template: str = INPUT_TEMPLATE
    query_instruction: str = BGE_QUERY_INSTRUCTION
    # Runtime-only settings (not part of the set identity).
    batch_size: int = 16  # fastest of 16/32/64 measured on this CPU (Phase 4)
    max_attempts: int = 3
    retry_base_seconds: float = 1.0
    threads: int = 0  # 0 = torch default
    norm_tolerance: float = 1e-3
    hnsw_m: int = 16
    hnsw_ef_construction: int = 64
    # Query-time HNSW candidate list (docs/experiments/VECTOR_INDEX_BENCHMARK.md): real
    # questions gave recall@10 0.94 at 40, 0.995 at 100, 1.0 at 200, all < 8 ms; 200 also
    # keeps k rows under post-filtering (pgvector 0.6 has no iterative scans).
    hnsw_ef_search: int = 200

    def identity(self) -> dict:
        return {k: getattr(self, k) for k in IDENTITY_FIELDS}

    def config_hash(self) -> str:
        payload = json.dumps(self.identity(), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()


def load_embedding_config(**overrides) -> EmbeddingConfig:
    cfg = EmbeddingConfig()
    known = {f.name for f in fields(cfg)}
    values = {k: v for k, v in overrides.items() if v is not None}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown embedding setting(s): {sorted(unknown)}")
    cfg = replace(cfg, **values)
    if cfg.distance != "cosine":
        raise ValueError("only cosine distance is supported (embedding_sets.distance)")
    if not 1 <= cfg.dimensions <= 2000:
        raise ValueError("dimensions must be 1..2000 (pgvector HNSW limit for `vector`)")
    if cfg.batch_size < 1 or cfg.max_attempts < 1:
        raise ValueError("batch_size and max_attempts must be >= 1")
    return cfg


def describe(cfg: EmbeddingConfig) -> dict:
    return asdict(cfg)
