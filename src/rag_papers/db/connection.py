"""Database connection helper.

`DATABASE_URL` may be:
- `postgresql://...`   a real server (the Docker image in deploy/), or
- `pgserver:<dir>`     a local PostgreSQL started from the `pgserver` pip package with its
                       data directory at <dir> (relative paths resolve from the repo root).
                       Used for development while Docker is unavailable; the server stops
                       when the process exits and the data persists in <dir>.
"""

from __future__ import annotations

from pathlib import Path

import psycopg

from rag_papers.config import REPO_ROOT, SettingsError

_SERVERS: dict[Path, object] = {}


def resolve_uri(database_url: str, repo_root: Path = REPO_ROOT) -> str:
    if database_url.startswith(("postgresql://", "postgres://")):
        return database_url
    if database_url.startswith("pgserver:"):
        try:
            import pgserver
        except ImportError as exc:  # pragma: no cover - dev dependency
            raise SettingsError("pgserver URL requires the `pgserver` package (dev extra)") from exc
        path = Path(database_url.removeprefix("pgserver:")).expanduser()
        if not path.is_absolute():
            path = repo_root / path
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path not in _SERVERS:
            _SERVERS[path] = pgserver.get_server(path, cleanup_mode="stop")
        return _SERVERS[path].get_uri()  # type: ignore[attr-defined]
    raise SettingsError("DATABASE_URL must be postgresql://... or pgserver:<dir>")


def connect(database_url: str, **kwargs) -> psycopg.Connection:
    return psycopg.connect(resolve_uri(database_url), **kwargs)
