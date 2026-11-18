"""Runtime settings loaded from environment variables (optionally via `.env`).

Two independent groups:
- `Settings` / `load_settings()`: dataset paths for profiling and ingestion (Phase 1).
- `ServiceSettings` / `load_service_settings()`: database, models and retrieval parameters
  for the RAG service (Phase 2 scaffolding; consumed from M1 onwards).

Secrets are deliberately absent: the Anthropic SDK resolves `ANTHROPIC_API_KEY` (or an
`ant auth login` profile) itself, so no key ever passes through these objects.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR"}


class SettingsError(ValueError):
    """Raised when configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    dataset_dir: Path
    data_dir: Path
    log_level: str = "INFO"

    @property
    def profile_dir(self) -> Path:
        """Git-ignored output directory for Phase 1 profiling artifacts."""
        return self.data_dir / "profile"


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
    except ValueError:
        return False
    return True


def load_settings(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> Settings:
    """Build settings. Real environment variables override values in `.env`."""
    env_file = env_file if env_file is not None else repo_root / ".env"
    values: dict[str, str] = {}
    if env_file.is_file():
        values.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    values.update(os.environ if environ is None else environ)

    raw_dataset = (values.get("DATASET_DIR") or "").strip()
    if not raw_dataset or raw_dataset.startswith("<"):
        raise SettingsError("DATASET_DIR is not set; copy .env.example to .env and set it")
    dataset_dir = Path(raw_dataset).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise SettingsError(f"DATASET_DIR does not exist or is not a directory: {dataset_dir}")
    if _is_within(dataset_dir, repo_root.resolve()):
        raise SettingsError("DATASET_DIR must be outside the repository (dataset is read-only)")

    raw_data = (values.get("DATA_DIR") or "./data").strip()
    data_dir = Path(raw_data).expanduser()
    if not data_dir.is_absolute():
        data_dir = repo_root / data_dir
    data_dir = data_dir.resolve()
    if _is_within(data_dir, dataset_dir) or data_dir == dataset_dir:
        raise SettingsError("DATA_DIR must not be inside DATASET_DIR (never write to the dataset)")

    log_level = (values.get("LOG_LEVEL") or "INFO").strip().upper()
    if log_level not in _LOG_LEVELS:
        raise SettingsError(f"LOG_LEVEL must be one of {sorted(_LOG_LEVELS)}, got {log_level!r}")

    return Settings(dataset_dir=dataset_dir, data_dir=data_dir, log_level=log_level)


# --------------------------------------------------------------------------- service settings

# Selected in Phase 2 (ARCHITECTURE.md §5). Pinned revisions are recorded in the
# architecture document; changing a model creates a new embedding set (migration 0006).
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMENSIONS = 384  # checked against the model at load time (rag_papers.index)
# Reranking is OFF by default: no candidate met the pre-registered gain/latency rule on this
# CPU (docs/experiments/RETRIEVAL_BENCHMARK.md). Set RERANKER_MODEL to enable it (experiment).
DEFAULT_RERANKER_MODEL: str | None = None
DEFAULT_GENERATION_MODEL = "claude-opus-5-5"
_EFFORTS = {"low", "medium", "high", "xhigh", "max"}


@dataclass(frozen=True)
class RetrievalParams:
    lexical_top_k: int = 50
    vector_top_k: int = 50
    rrf_k: int = 60
    rerank_candidates: int = 30
    context_chunks: int = 10
    context_token_budget: int = 12_000
    max_parents_per_paper: int = 3


@dataclass(frozen=True)
class ServiceSettings:
    database_url: str = field(repr=False)  # may embed a password: never printed
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
    reranker_model: str | None = DEFAULT_RERANKER_MODEL  # None = no reranking stage
    generation_model: str = DEFAULT_GENERATION_MODEL
    generation_effort: str = "medium"
    retrieval: RetrievalParams = field(default_factory=RetrievalParams)
    log_level: str = "INFO"


def _int(values: Mapping[str, str], key: str, default: int, minimum: int = 1) -> int:
    raw = (values.get(key) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise SettingsError(f"{key} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise SettingsError(f"{key} must be >= {minimum}, got {value}")
    return value


def load_service_settings(
    env_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> ServiceSettings:
    """Build service settings. Real environment variables override values in `.env`."""
    env_file = env_file if env_file is not None else repo_root / ".env"
    values: dict[str, str] = {}
    if env_file.is_file():
        values.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
    values.update(os.environ if environ is None else environ)

    database_url = (values.get("DATABASE_URL") or "").strip()
    if not database_url or database_url.startswith("<"):
        raise SettingsError("DATABASE_URL is not set (see .env.example)")
    if not database_url.startswith(("postgresql://", "postgres://", "pgserver:")):
        raise SettingsError("DATABASE_URL must be a postgresql:// URL or pgserver:<dir>")

    effort = (values.get("GENERATION_EFFORT") or "medium").strip().lower()
    if effort not in _EFFORTS:
        raise SettingsError(f"GENERATION_EFFORT must be one of {sorted(_EFFORTS)}")

    dims = _int(values, "EMBEDDING_DIMENSIONS", DEFAULT_EMBEDDING_DIMENSIONS)
    if dims > 2000:
        raise SettingsError("EMBEDDING_DIMENSIONS > 2000 cannot use a pgvector HNSW `vector` index")

    retrieval = RetrievalParams(
        lexical_top_k=_int(values, "RETRIEVAL_LEXICAL_TOP_K", RetrievalParams.lexical_top_k),
        vector_top_k=_int(values, "RETRIEVAL_VECTOR_TOP_K", RetrievalParams.vector_top_k),
        rrf_k=_int(values, "RETRIEVAL_RRF_K", RetrievalParams.rrf_k),
        rerank_candidates=_int(
            values, "RETRIEVAL_RERANK_CANDIDATES", RetrievalParams.rerank_candidates
        ),
        context_chunks=_int(values, "RETRIEVAL_CONTEXT_CHUNKS", RetrievalParams.context_chunks),
        context_token_budget=_int(
            values,
            "RETRIEVAL_CONTEXT_TOKEN_BUDGET",
            RetrievalParams.context_token_budget,
            minimum=1000,
        ),
        max_parents_per_paper=_int(
            values, "RETRIEVAL_MAX_PARENTS_PER_PAPER", RetrievalParams.max_parents_per_paper
        ),
    )
    if retrieval.rerank_candidates > retrieval.lexical_top_k + retrieval.vector_top_k:
        raise SettingsError("RETRIEVAL_RERANK_CANDIDATES exceeds the fused candidate pool")
    if retrieval.context_chunks > retrieval.rerank_candidates:
        raise SettingsError("RETRIEVAL_CONTEXT_CHUNKS exceeds RETRIEVAL_RERANK_CANDIDATES")

    log_level = (values.get("LOG_LEVEL") or "INFO").strip().upper()
    if log_level not in _LOG_LEVELS:
        raise SettingsError(f"LOG_LEVEL must be one of {sorted(_LOG_LEVELS)}, got {log_level!r}")

    return ServiceSettings(
        database_url=database_url,
        embedding_model=(values.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip(),
        embedding_dimensions=dims,
        reranker_model=(values.get("RERANKER_MODEL") or "").strip() or DEFAULT_RERANKER_MODEL,
        generation_model=(values.get("GENERATION_MODEL") or DEFAULT_GENERATION_MODEL).strip(),
        generation_effort=effort,
        retrieval=retrieval,
        log_level=log_level,
    )
