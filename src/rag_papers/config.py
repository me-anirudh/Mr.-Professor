"""Runtime settings loaded from environment variables (optionally via `.env`).

Only path/runtime settings exist so far. Provider settings are added by the
phase that needs them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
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
