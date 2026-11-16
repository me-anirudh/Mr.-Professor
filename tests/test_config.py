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
