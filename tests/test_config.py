from __future__ import annotations

from pathlib import Path

import pytest

from rag_papers.config import SettingsError, load_settings


@pytest.fixture()
def layout(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    dataset = tmp_path / "dataset"
    repo.mkdir()
    dataset.mkdir()
    return repo, dataset


def _load(repo: Path, env: dict[str, str], env_file: Path | None = None):
    return load_settings(env_file=env_file or repo / ".env", environ=env, repo_root=repo)


def test_valid_settings_resolve_relative_data_dir(layout) -> None:
    repo, dataset = layout
    s = _load(repo, {"DATASET_DIR": str(dataset)})
    assert s.dataset_dir == dataset.resolve()
    assert s.data_dir == (repo / "data").resolve()
    assert s.profile_dir == s.data_dir / "profile"
    assert s.log_level == "INFO"


def test_env_file_is_read_and_environ_overrides(layout) -> None:
    repo, dataset = layout
    (repo / ".env").write_text(f"DATASET_DIR={dataset}\nLOG_LEVEL=debug\n")
    assert _load(repo, {}).log_level == "DEBUG"
    assert _load(repo, {"LOG_LEVEL": "ERROR"}).log_level == "ERROR"


@pytest.mark.parametrize("value", ["", "<absolute path to the papers directory>"])
def test_missing_or_placeholder_dataset_dir_fails(layout, value: str) -> None:
    repo, _ = layout
    with pytest.raises(SettingsError, match="not set"):
        _load(repo, {"DATASET_DIR": value})


def test_nonexistent_dataset_dir_fails(layout, tmp_path: Path) -> None:
    repo, _ = layout
    with pytest.raises(SettingsError, match="does not exist"):
        _load(repo, {"DATASET_DIR": str(tmp_path / "nope")})


def test_dataset_inside_repo_is_rejected(layout) -> None:
    repo, _ = layout
    inner = repo / "papers"
    inner.mkdir()
    with pytest.raises(SettingsError, match="outside the repository"):
        _load(repo, {"DATASET_DIR": str(inner)})


def test_data_dir_inside_dataset_is_rejected(layout) -> None:
    repo, dataset = layout
    with pytest.raises(SettingsError, match="DATA_DIR"):
        _load(repo, {"DATASET_DIR": str(dataset), "DATA_DIR": str(dataset / "out")})


def test_invalid_log_level_fails(layout) -> None:
    repo, dataset = layout
    with pytest.raises(SettingsError, match="LOG_LEVEL"):
        _load(repo, {"DATASET_DIR": str(dataset), "LOG_LEVEL": "LOUD"})


def test_real_env_points_outside_repo_if_present() -> None:
    """Integration check of the developer's actual .env (skipped if absent)."""
    from rag_papers.config import REPO_ROOT

    if not (REPO_ROOT / ".env").is_file():
        pytest.skip("no .env")
    s = load_settings()
    assert s.dataset_dir.is_dir()


# ----------------------------------------------------------------- service settings

from rag_papers.config import (  # noqa: E402
    DEFAULT_GENERATION_MODEL,
    RetrievalParams,
    load_service_settings,
)

DB = "postgresql://rag:secret-pw@127.0.0.1:5432/rag_papers"


def _svc(tmp_path: Path, env: dict[str, str]):
    return load_service_settings(env_file=tmp_path / "none.env", environ=env, repo_root=tmp_path)


def test_service_settings_defaults(tmp_path: Path) -> None:
    s = _svc(tmp_path, {"DATABASE_URL": DB})
    assert s.generation_model == DEFAULT_GENERATION_MODEL == "claude-opus-5-5"
    assert s.generation_effort == "medium"
    assert s.retrieval == RetrievalParams()
    assert s.embedding_model == "BAAI/bge-small-en-v1.5" and s.embedding_dimensions == 384
    assert s.reranker_model is None  # reranking off by default (Phase 2 benchmark)
    assert "secret-pw" not in repr(s)  # database URL never printed
    enabled = _svc(tmp_path, {"DATABASE_URL": DB, "RERANKER_MODEL": "some/reranker"})
    assert enabled.reranker_model == "some/reranker"


def test_service_settings_overrides(tmp_path: Path) -> None:
    s = _svc(
        tmp_path,
        {
            "DATABASE_URL": DB,
            "GENERATION_EFFORT": "HIGH",
            "RETRIEVAL_CONTEXT_CHUNKS": "8",
            "EMBEDDING_DIMENSIONS": "384",
        },
    )
    assert s.generation_effort == "high"
    assert s.retrieval.context_chunks == 8
    assert s.embedding_dimensions == 384


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({}, "DATABASE_URL is not set"),
        ({"DATABASE_URL": "<postgres url>"}, "DATABASE_URL is not set"),
        ({"DATABASE_URL": "mysql://x"}, "postgresql://"),
        ({"DATABASE_URL": "sqlite:///x.db"}, "pgserver"),
        ({"DATABASE_URL": DB, "GENERATION_EFFORT": "turbo"}, "GENERATION_EFFORT"),
        ({"DATABASE_URL": DB, "EMBEDDING_DIMENSIONS": "3072"}, "2000"),
        ({"DATABASE_URL": DB, "RETRIEVAL_VECTOR_TOP_K": "abc"}, "integer"),
        ({"DATABASE_URL": DB, "RETRIEVAL_VECTOR_TOP_K": "0"}, ">= 1"),
        ({"DATABASE_URL": DB, "RETRIEVAL_CONTEXT_CHUNKS": "40"}, "CONTEXT_CHUNKS"),
        ({"DATABASE_URL": DB, "RETRIEVAL_RERANK_CANDIDATES": "500"}, "candidate pool"),
    ],
)
def test_service_settings_validation(tmp_path: Path, env: dict, match: str) -> None:
    with pytest.raises(SettingsError, match=match):
        _svc(tmp_path, env)


def test_env_example_documents_every_service_variable() -> None:
    """Every variable read by load_service_settings must be listed in .env.example."""
    import re

    from rag_papers.config import REPO_ROOT

    src = (REPO_ROOT / "src" / "rag_papers" / "config.py").read_text("utf-8")
    body = src.split("def load_service_settings")[1]
    used = set(re.findall(r'values\.get\("([A-Z0-9_]+)"\)|_int\(values, "([A-Z0-9_]+)"', body))
    used = {a or b for a, b in used}
    assert {"DATABASE_URL", "GENERATION_EFFORT", "RETRIEVAL_RRF_K"} <= used  # regex sanity
    example = (REPO_ROOT / ".env.example").read_text("utf-8")
    documented = set(re.findall(r"^([A-Z][A-Z0-9_]+)=", example, re.M))
    assert used <= documented, f"undocumented: {sorted(used - documented)}"
