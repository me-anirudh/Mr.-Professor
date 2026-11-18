"""Embedding providers.

`Embedder` is the protocol the indexer depends on; tests use a deterministic fake. The
production implementation runs the pinned sentence-transformers model locally on CPU (no
API, no credentials, no rate limits). `TransientEmbeddingError` / `RateLimitError` let a
future hosted provider signal retryable failures; the indexer backs off on them.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rag_papers.index.config import EmbeddingConfig


class ModelMismatchError(RuntimeError):
    """The loaded model does not match the configuration (dimensions, pooling, length...)."""


class TransientEmbeddingError(RuntimeError):
    """A retryable failure (timeout, temporary resource problem)."""


class RateLimitError(TransientEmbeddingError):
    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class Embedder(Protocol):
    name: str
    revision: str
    dimensions: int
    max_input_tokens: int

    def count_tokens(self, texts: list[str]) -> list[int]:
        """Model tokens per text, including special tokens (what the model would see)."""
        ...

    def embed(self, texts: list[str]) -> np.ndarray:
        """float32 array of shape (len(texts), dimensions)."""
        ...


class SentenceTransformerEmbedder:
    """Local CPU embedder. Verifies the loaded model against the configuration."""

    def __init__(self, cfg: EmbeddingConfig):
        import torch
        from sentence_transformers import SentenceTransformer

        if cfg.threads:
            torch.set_num_threads(cfg.threads)
        self.model = SentenceTransformer(
            cfg.model_name,
            revision=cfg.model_revision,
            device="cpu",
            trust_remote_code=False,  # never execute repository code
            # float32: bfloat16 weights are slower on this CPU (Phase 2 measurement).
            model_kwargs={"dtype": torch.float32},
        )
        self.name = cfg.model_name
        self.revision = cfg.model_revision
        self.batch_size = cfg.batch_size
        self.normalize = cfg.normalized
        dims = self.model.get_embedding_dimension()
        if dims != cfg.dimensions:
            raise ModelMismatchError(
                f"model has {dims} dimensions, config expects {cfg.dimensions}"
            )
        if self.model.max_seq_length < cfg.max_input_tokens:
            raise ModelMismatchError(
                f"model max_seq_length {self.model.max_seq_length} < {cfg.max_input_tokens}"
            )
        modules = [type(m).__name__ for m in self.model]
        pooling = next((m for m in self.model if type(m).__name__ == "Pooling"), None)
        # sentence-transformers >= 6 exposes `pooling_mode`; older versions boolean flags.
        mode = getattr(pooling, "pooling_mode", None) or (
            "cls" if getattr(pooling, "pooling_mode_cls_token", False) else None
        )
        if cfg.pooling == "cls" and mode != "cls":
            raise ModelMismatchError(f"expected CLS pooling, model modules: {modules}")
        if cfg.normalized and "Normalize" not in modules:
            raise ModelMismatchError(f"expected a Normalize module, model modules: {modules}")
        self.dimensions = dims
        self.max_input_tokens = cfg.max_input_tokens

    def count_tokens(self, texts: list[str]) -> list[int]:
        if not texts:  # the HF tokenizer raises IndexError on an empty batch
            return []
        enc = self.model.tokenizer(texts, add_special_tokens=True, truncation=False)
        return [len(ids) for ids in enc["input_ids"]]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=np.float32)
