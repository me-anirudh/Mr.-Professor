"""Embedding / vector-index CLI.

    python -m rag_papers.index embed   [--only ID ...] [--limit N] [--batch-size N]
                                       [--retry-failed] [--activate]
    python -m rag_papers.index status
    python -m rag_papers.index verify  [--set N] [--recall] [--queries N]
    python -m rag_papers.index activate <set_id>
    python -m rag_papers.index prune   [--inactive-files] [--orphan-cache] [--retired-sets]
                                       [--yes]

`embed` is incremental: it only embeds chunks without a vector in the configured set, then
builds the set's HNSW index and validates the set. `--activate` makes it the active set if
validation passed. `prune` is a dry run unless `--yes` is given.
Uses DATABASE_URL from .env. Set HF_HUB_OFFLINE=1 to load the model from the local cache.
"""

from __future__ import annotations

import argparse
import json
import sys

from rag_papers.config import load_service_settings
from rag_papers.db import migrate
from rag_papers.db.connection import connect
from rag_papers.index import indexer, verify
from rag_papers.index.config import load_embedding_config


def _conn():
    conn = connect(load_service_settings().database_url)
    conn.autocommit = True
    return conn


def _log(msg: str) -> None:
    print(msg, flush=True)


def _print_checks(rep: dict) -> None:
    print(f"embedding set {rep['set_id']} ({rep['status']}): {'OK' if rep['ok'] else 'PROBLEMS'}")
    for c in rep["checks"]:
        mark = "info" if c["info"] else ("ok" if c["ok"] else "FAIL")
        extra = f"  ({c['detail']})" if c["detail"] else ""
        print(f"  [{mark:>4}] {c['name']}: {c['value']}{extra}")


def cmd_embed(a) -> int:
    from rag_papers.index.embedder import SentenceTransformerEmbedder

    settings = load_service_settings()
    cfg = load_embedding_config(
        model_name=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        batch_size=a.batch_size,
    )
    embedder = SentenceTransformerEmbedder(cfg)
    with _conn() as conn:
        migrate.apply(conn)
        res = indexer.embed_chunks(
            conn,
            embedder,
            cfg,
            only=set(a.only) if a.only else None,
            limit=a.limit,
            retry_failed=a.retry_failed,
            log=_log,
        )
        print(f"run {res.run_id} (set {res.set_id}) finished in {res.seconds}s: {dict(res.counts)}")
        if a.limit is not None or a.only:
            print("partial selection: index build and validation skipped")
            return 0
        checks = verify.check_storage(conn, res.set_id, cfg.norm_tolerance)
        fin = indexer.finalize_set(conn, res.set_id, cfg, checks, log=_log)
        _print_checks(verify.check_storage(conn, res.set_id, cfg.norm_tolerance))
        print(f"set {res.set_id}: {fin['status']}")
        if a.activate:
            indexer.activate_set(conn, res.set_id)
            print(f"set {res.set_id} is now active")
    return 0 if checks["ok"] else 1


def cmd_status(_a) -> int:
    with _conn() as conn:
        sets = conn.execute(
            "SELECT id, model_name, model_revision, dimensions, status, created_at,"
            " validated_at, activated_at FROM embedding_sets ORDER BY id"
        ).fetchall()
        if not sets:
            print("no embedding sets")
        for sid, model, rev, dims, status, created, validated, activated in sets:
            cov = indexer.coverage(conn, sid)
            has_index = conn.execute(
                "SELECT to_regclass(%s) IS NOT NULL", (indexer.index_name(sid),)
            ).fetchone()[0]
            print(f"set {sid}: {model}@{rev[:12]} {dims}-d [{status}] index={has_index}")
            print(
                f"  {json.dumps(cov)}  created {created:%Y-%m-%d %H:%M}"
                f"{f', validated {validated:%Y-%m-%d %H:%M}' if validated else ''}"
                f"{f', activated {activated:%Y-%m-%d %H:%M}' if activated else ''}"
            )
        runs = conn.execute(
            "SELECT id, embedding_set_id, status, stats->>'seconds', stats->>'embedded',"
            " stats->>'restored_from_cache' FROM embedding_runs ORDER BY id DESC LIMIT 5"
        ).fetchall()
        for r in runs:
            print(f"  run {r[0]} set {r[1]} {r[2]}: {r[3]}s, embedded {r[4]}, restored {r[5]}")
    return 0


def _set_id(conn, given: int | None) -> int:
    if given is not None:
        return given
    row = conn.execute(
        "SELECT id FROM embedding_sets ORDER BY (status = 'active') DESC, id DESC LIMIT 1"
    ).fetchone()
    if row is None:
        sys.exit("no embedding sets")
    return row[0]


def cmd_verify(a) -> int:
    with _conn() as conn:
        sid = _set_id(conn, a.set)
        rep = verify.check_storage(conn, sid)
        _print_checks(rep)
        print(f"  sizes (MB): {verify.storage_sizes(conn)}")
        if a.recall:
            print(json.dumps(verify.measure_index(conn, sid, queries=a.queries), indent=1))
    return 0 if rep["ok"] else 1


def cmd_activate(a) -> int:
    with _conn() as conn:
        indexer.activate_set(conn, a.set_id)
    print(f"set {a.set_id} is now active")
    return 0


def cmd_prune(a) -> int:
    with _conn() as conn:
        out = indexer.prune(
            conn, a.inactive_files, a.orphan_cache, a.retired_sets, dry_run=not a.yes
        )
    print(json.dumps(out))
    if not a.yes:
        print("dry run: nothing deleted (add --yes to delete)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rag_papers.index")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed", help="embed chunks without vectors (incremental)")
    e.add_argument("--only", nargs="*", help="arXiv IDs to restrict to")
    e.add_argument("--limit", type=int)
    e.add_argument("--batch-size", type=int)
    e.add_argument(
        "--retry-failed", action="store_true", help="also retry invalid_input / too_long failures"
    )
    e.add_argument("--activate", action="store_true")
    e.set_defaults(fn=cmd_embed)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    v = sub.add_parser("verify")
    v.add_argument("--set", type=int)
    v.add_argument("--recall", action="store_true", help="HNSW vs exact recall and latency")
    v.add_argument("--queries", type=int, default=200)
    v.set_defaults(fn=cmd_verify)
    ac = sub.add_parser("activate")
    ac.add_argument("set_id", type=int)
    ac.set_defaults(fn=cmd_activate)
    p = sub.add_parser("prune", help="remove obsolete vectors (dry run by default)")
    p.add_argument("--inactive-files", action="store_true")
    p.add_argument("--orphan-cache", action="store_true")
    p.add_argument("--retired-sets", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_prune)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
