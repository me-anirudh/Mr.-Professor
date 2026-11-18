"""Model inputs and validation.

Input template `title_path_text/v1` (ARCHITECTURE §8.1): "<title> › <section path>", a
blank line, then the chunk text. Passages get no instruction prefix (bge model card). The
title is the resolved metadata title; if a paper has none, only the section path is used
(never an invented title). The template name is part of the embedding-set identity, so
changing it creates a new set.
"""

from __future__ import annotations

import hashlib

import numpy as np


def build_input(title: str | None, section_path: str, text: str) -> str:
    head = " › ".join(p for p in ((title or "").strip(), section_path.strip()) if p)
    return f"{head}\n\n{text}" if head else text


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_chunk(text: str | None, content_sha256: str, token_count: int) -> str | None:
    """Why a stored chunk must not be embedded, or None if it is valid."""
    if text is None or not text.strip():
        return "empty text"
    if sha256(text) != content_sha256:
        return "text does not match its stored content_sha256"
    if token_count <= 0:
        return "non-positive token_count"
    return None


def check_vectors(vectors: np.ndarray, n: int, dims: int, normalized: bool, tol: float) -> list:
    """Per-row problem description (None = valid) for an embedding batch."""
    if vectors.ndim != 2 or vectors.shape != (n, dims):
        return [f"batch shape {vectors.shape}, expected ({n}, {dims})"] * n
    problems: list[str | None] = []
    norms = np.linalg.norm(vectors, axis=1)
    for v, norm in zip(vectors, norms, strict=True):
        if not np.all(np.isfinite(v)):
            problems.append("non-finite values")
        elif norm == 0:
            problems.append("zero vector")
        elif normalized and abs(norm - 1.0) > tol:
            problems.append(f"norm {norm:.6f} is not 1")
        else:
            problems.append(None)
    return problems


def vector_literal(v: np.ndarray) -> str:
    """pgvector text form. float32 -> Python float -> repr round-trips exactly."""
    return "[" + ",".join(repr(x) for x in v.tolist()) + "]"


def parse_vector(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.strip("[]").split(",")], dtype=np.float32)
