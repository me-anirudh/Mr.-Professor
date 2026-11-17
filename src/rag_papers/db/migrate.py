"""Minimal, auditable SQL migration runner.

- Migrations are `db/migrations/NNNN_name.sql`, applied in numeric order, each in its own
  transaction, recorded in `schema_migrations` with a SHA-256 checksum.
- An applied migration whose file later changes is an error (never edit applied SQL; add a
  new migration instead).
- A migration may declare `-- requires-extension: <name>` header lines. If any required
  extension is not *available* on the server (`pg_available_extensions`), the migration is
  skipped (not recorded), so it applies automatically once the extension is installed --
  this is how the optional pg_textsearch BM25 index coexists with environments that lack it.

    python -m rag_papers.db.migrate            # uses DATABASE_URL from .env / environment
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import psycopg

from rag_papers.config import REPO_ROOT

MIGRATIONS_DIR = REPO_ROOT / "db" / "migrations"
_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
_REQUIRES = re.compile(r"^--\s*requires-extension:\s*([A-Za-z0-9_]+)\s*$", re.M)


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str
    checksum: str
    requires: tuple[str, ...]


def discover(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    found = []
    for p in sorted(directory.glob("*.sql")):
        m = _NAME.match(p.name)
        if not m:
            raise MigrationError(f"bad migration file name: {p.name}")
        sql = p.read_text("utf-8")
        found.append(
            Migration(
                version=int(m.group(1)),
                name=p.stem,
                sql=sql,
                checksum=hashlib.sha256(sql.encode("utf-8")).hexdigest(),
                requires=tuple(_REQUIRES.findall(sql)),
            )
        )
    versions = [m.version for m in found]
    if len(versions) != len(set(versions)):
        raise MigrationError("duplicate migration version numbers")
    return found


def apply(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> dict[str, list[str]]:
    """Apply pending migrations. Returns {'applied': [...], 'skipped': [...]}."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version integer PRIMARY KEY, name text NOT NULL, checksum text NOT NULL,"
        " applied_at timestamptz NOT NULL DEFAULT now())"
    )
    conn.commit()
    done = {
        v: (n, c)
        for v, n, c in conn.execute(
            "SELECT version, name, checksum FROM schema_migrations"
        ).fetchall()
    }
    available = {r[0] for r in conn.execute("SELECT name FROM pg_available_extensions")}
    # End the implicit transaction opened by the reads above; otherwise each
    # conn.transaction() below would be a SAVEPOINT inside it and a later failure (plus the
    # caller's rollback) would undo migrations already reported as applied.
    conn.commit()
    result: dict[str, list[str]] = {"applied": [], "skipped": []}
    for mig in discover(directory):
        if mig.version in done:
            if done[mig.version][1] != mig.checksum:
                raise MigrationError(f"applied migration {mig.name} was modified")
            continue
        missing = [e for e in mig.requires if e not in available]
        if missing:
            result["skipped"].append(f"{mig.name} (missing extension: {', '.join(missing)})")
            continue
        with conn.transaction():
            conn.execute(mig.sql)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                (mig.version, mig.name, mig.checksum),
            )
        result["applied"].append(mig.name)
    return result


def main() -> int:
    from rag_papers.config import load_service_settings
    from rag_papers.db.connection import connect

    settings = load_service_settings()
    with connect(settings.database_url) as conn:
        result = apply(conn)
    for name in result["applied"]:
        print(f"applied: {name}")
    for name in result["skipped"]:
        print(f"skipped: {name}")
    if not result["applied"] and not result["skipped"]:
        print("database is up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
