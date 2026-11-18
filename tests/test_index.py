"""Phase 4 embedding and vector storage tests.

Three kinds, labelled in each test's docstring:
- [unit]: pure functions, no database, no model.
- [integration, real PostgreSQL + fake embedder]: a throwaway pgserver database (PG 16.2,
  pgvector 0.6.2) and a deterministic fake embedder, so the storage, versioning, recovery
  and indexing logic is exercised for real while model faults can be injected.
- [integration, real model]: the pinned bge-small model from the local Hugging Face cache
  (skipped when it is not cached).
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import replace

import numpy as np
import pytest

from rag_papers.index import indexer, verify
from rag_papers.index.config import EmbeddingConfig, load_embedding_config
from rag_papers.index.embedder import ModelMismatchError, RateLimitError
from rag_papers.index.inputs import build_input, check_chunk, check_vectors, sha256

pgserver = pytest.importorskip("pgserver")
psycopg = pytest.importorskip("psycopg")

from rag_papers.db import migrate  # noqa: E402

DIMS = 8
CFG = load_embedding_config(
    model_name="fake-model",
    model_revision="v1",
    dimensions=DIMS,
    batch_size=4,
    retry_base_seconds=0.0,
    max_input_tokens=64,
)


class FakeEmbedder:
    """Deterministic unit vectors from a hash of the text; optional injected faults.
    Like the real tokenizer, it rejects an empty batch (a no-op run must not call it)."""

    def __init__(self, cfg: EmbeddingConfig = CFG, dims: int | None = None, fail=None):
        self.name, self.revision = cfg.model_name, cfg.model_revision
        self.dimensions = dims or cfg.dimensions
        self.max_input_tokens = cfg.max_input_tokens
        self.calls = 0
        self.embedded_texts: list[str] = []
        self.fail = fail  # callable(call_no, texts) -> None or raises

    def count_tokens(self, texts):
        if not texts:
            raise IndexError("list index out of range")  # what the HF tokenizer does
        return [len(t.split()) + 2 for t in texts]

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            self.fail(self.calls, texts)
        out = []
        for t in texts:
            seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).normal(size=self.dimensions).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        self.embedded_texts += texts
        return np.stack(out)


# ---------------------------------------------------------------- unit tests


def test_config_identity_hash_ignores_runtime_settings() -> None:
    """[unit] Identity fields define the set; batch size etc. do not."""
    base = EmbeddingConfig()
    assert replace(base, batch_size=64).config_hash() == base.config_hash()
    assert replace(base, model_revision="other").config_hash() != base.config_hash()
    assert replace(base, input_template="x/v2").config_hash() != base.config_hash()
    with pytest.raises(ValueError):
        load_embedding_config(distance="l2")
    with pytest.raises(ValueError):
        load_embedding_config(colour="blue")


def test_inputs_and_validation() -> None:
    """[unit] Input template, chunk checks and vector checks."""
    assert build_input("T", "1 Intro", "body") == "T › 1 Intro\n\nbody"
    assert build_input(None, "1 Intro", "body") == "1 Intro\n\nbody"  # no invented title
    assert check_chunk("text", sha256("text"), 3) is None
    assert check_chunk("   ", sha256("   "), 3) == "empty text"
    assert "content_sha256" in check_chunk("text", sha256("other"), 3)
    good = np.eye(3, DIMS, dtype=np.float32)
    assert check_vectors(good, 3, DIMS, True, 1e-3) == [None, None, None]
    bad = good.copy()
    bad[0, 0], bad[1] = np.nan, 0
    bad[2] *= 2
    probs = check_vectors(bad, 3, DIMS, True, 1e-3)
    assert probs[0] == "non-finite values" and probs[1] == "zero vector" and "norm" in probs[2]
    assert "batch shape" in check_vectors(good, 4, DIMS, True, 1e-3)[0]


# ---------------------------------------------------------------- database fixtures


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="delete")
    yield srv
    srv.cleanup()


@pytest.fixture()
def conn(server):
    name = f"idx_{uuid.uuid4().hex[:12]}"  # unique: hash(object()) can repeat
    with psycopg.connect(server.get_uri(), autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    with psycopg.connect(server.get_uri().rsplit("/", 1)[0] + f"/{name}", autocommit=True) as c:
        migrate.apply(c)
        yield c
    with psycopg.connect(server.get_uri(), autocommit=True) as admin:
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')


def _file_sha(arxiv_id: str, version: int = 1) -> str:
    return hashlib.sha256(f"{arxiv_id}-{version}".encode()).hexdigest()


def _add_paper(conn, arxiv_id: str, texts: list[str], version: int = 1, title=True) -> str:
    """A stored paper: document, active file, one section, one parent, child chunks."""
    sha = _file_sha(arxiv_id, version)
    conn.execute("INSERT INTO documents (arxiv_id) VALUES (%s) ON CONFLICT DO NOTHING", (arxiv_id,))
    if title:
        conn.execute(
            "INSERT INTO document_metadata (arxiv_id, field, source, value, confidence)"
            " VALUES (%s, 'title', 'arxiv_registry', to_jsonb(%s::text), 'verified')"
            " ON CONFLICT DO NOTHING",
            (arxiv_id, f"Paper {arxiv_id}"),
        )
    conn.execute("UPDATE document_files SET is_active = false WHERE arxiv_id = %s", (arxiv_id,))
    conn.execute(
        "INSERT INTO document_files (sha256, arxiv_id, source_path, size_bytes, page_count,"
        " pdf_class, chunker_version) VALUES (%s, %s, %s, 100, 3, 'digital', '1.0.2+x')",
        (sha, arxiv_id, f"{arxiv_id}/paper.pdf"),
    )
    conn.execute(
        "INSERT INTO source_files (source_path, sha256, extension, detected_type, document_id,"
        " status) VALUES (%s, %s, 'pdf', 'pdf', %s, 'processed') ON CONFLICT (source_path)"
        " DO UPDATE SET sha256 = EXCLUDED.sha256",
        (f"{arxiv_id}/paper.pdf", sha, arxiv_id),
    )
    sec = conn.execute(
        "INSERT INTO sections (file_sha256, ordinal, level, heading, heading_source,"
        " page_start, page_end) VALUES (%s, 0, 1, '1 Intro', 'outline', 1, 3) RETURNING id",
        (sha,),
    ).fetchone()[0]
    parent = conn.execute(
        "INSERT INTO chunks (file_sha256, arxiv_id, section_id, ordinal, chunk_type,"
        " section_path, text, page_start, page_end, token_count, content_sha256)"
        " VALUES (%s, %s, %s, 0, 'parent', '1 Intro', %s, 1, 3, 50, %s) RETURNING id",
        (sha, arxiv_id, sec, " ".join(texts), sha256(" ".join(texts))),
    ).fetchone()[0]
    for i, t in enumerate(texts, start=1):
        conn.execute(
            "INSERT INTO chunks (file_sha256, arxiv_id, section_id, parent_chunk_id, ordinal,"
            " chunk_type, section_path, text, page_start, page_end, token_count,"
            " content_sha256) VALUES (%s, %s, %s, %s, %s, 'body', '1 Intro', %s, 1, 2, 5, %s)",
            (sha, arxiv_id, sec, parent, i, t, sha256(t)),
        )
    return sha


def _texts(prefix: str, n: int) -> list[str]:
    return [f"{prefix} passage {i} about reward hacking and oversight." for i in range(n)]


def _count(conn, sql, params=()):
    return conn.execute(sql, params).fetchone()[0]


# ---------------------------------------------------------------- integration tests


def test_embed_validate_index_and_idempotent_rerun(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] Embeds every child chunk once,
    validates, builds the per-set HNSW index; a re-run changes nothing."""
    _add_paper(conn, "2401.00001", _texts("a", 6))
    _add_paper(conn, "2401.00002", _texts("b", 5))
    emb = FakeEmbedder()
    res = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res.counts["embedded"] == 11 and res.counts["restored_from_cache"] == 0
    assert all(" › 1 Intro\n\n" in t and t.startswith("Paper ") for t in emb.embedded_texts)
    checks = verify.check_storage(conn, res.set_id)
    fin = indexer.finalize_set(conn, res.set_id, CFG, checks, log=lambda *_: None)
    assert fin["status"] == "ready" and fin["coverage"]["missing"] == 0
    rep = verify.check_storage(conn, res.set_id)
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    # Stored vectors are retrievable and comparable through the index.
    m = verify.measure_index(conn, res.set_id, queries=5, k=3, ef_search_values=(40,))
    assert m["hnsw"][40]["self_is_first"] == 1.0 and m["hnsw"][40]["recall_at_k"] == 1.0
    # Provenance columns match the chunks.
    assert (
        _count(
            conn,
            "SELECT count(*) FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id"
            " WHERE e.file_sha256 = c.file_sha256 AND e.content_sha256 = c.content_sha256"
            " AND e.chunker_version = '1.0.2+x'",
        )
        == 11
    )
    calls = emb.calls
    res2 = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res2.set_id == res.set_id and res2.counts["candidates"] == 0
    assert (
        conn.execute("SELECT status FROM embedding_runs ORDER BY id DESC LIMIT 1").fetchone()[0]
        == "succeeded"
    )
    assert emb.calls == calls and _count(conn, "SELECT count(*) FROM chunk_embeddings") == 11


def test_invalid_and_too_long_chunks_are_recorded_not_embedded(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] Unverifiable or over-long chunks are
    never embedded; they are recorded as failures and not retried by default."""
    _add_paper(conn, "2401.00001", _texts("a", 3) + [" ", "word " * 100])
    conn.execute(
        "UPDATE chunks SET content_sha256 = %s WHERE ordinal = 1 AND chunk_type <> 'parent'",
        ("0" * 64,),
    )
    emb = FakeEmbedder()
    res = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res.counts["embedded"] == 2
    assert res.counts["invalid_input"] == 2 and res.counts["too_long"] == 1
    reasons = sorted(r[0] for r in conn.execute("SELECT reason FROM embedding_failures"))
    assert reasons == ["invalid_input", "invalid_input", "too_long"]
    assert not any(t.strip().endswith("word") for t in emb.embedded_texts)
    rep = verify.check_storage(conn, res.set_id)
    failed = next(c for c in rep["checks"] if c["name"].startswith("failed chunks"))
    assert failed["value"] == 3 and not rep["ok"]
    res2 = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res2.counts["candidates"] == 0  # deterministic failures are not retried


def test_reprocessed_paper_restores_vectors_from_cache(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] Phase 3 reprocessing regenerates chunk
    ids; unchanged inputs are restored from the cache, changed ones re-embedded."""
    texts = _texts("a", 5)
    _add_paper(conn, "2401.00001", texts)
    emb = FakeEmbedder()
    indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    old_ids = {r[0] for r in conn.execute("SELECT chunk_id FROM chunk_embeddings")}
    # Same file reprocessed (delete-then-insert, as store_document does), one text changed.
    sha = _file_sha("2401.00001")
    conn.execute("DELETE FROM chunks WHERE file_sha256 = %s", (sha,))
    conn.execute("DELETE FROM sections WHERE file_sha256 = %s", (sha,))
    conn.execute("DELETE FROM document_files WHERE sha256 = %s", (sha,))
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 0  # cascaded
    _add_paper(conn, "2401.00001", texts[:4] + ["a brand new passage about deception."])
    before = len(emb.embedded_texts)
    res = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res.counts["restored_from_cache"] == 4 and res.counts["embedded"] == 1
    assert len(emb.embedded_texts) - before == 1
    new_ids = {r[0] for r in conn.execute("SELECT chunk_id FROM chunk_embeddings")}
    assert len(new_ids) == 5 and not (new_ids & old_ids)


def test_new_paper_version_is_indexed_incrementally_and_old_one_pruned_on_request(conn):
    """[integration, real PostgreSQL + fake embedder] Only the changed paper is embedded;
    superseded-file vectors stay until an explicit prune."""
    _add_paper(conn, "2401.00001", _texts("a", 4))
    _add_paper(conn, "2401.00002", _texts("b", 4))
    emb = FakeEmbedder()
    indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    _add_paper(conn, "2401.00002", _texts("b2", 3), version=2)  # new version, old inactive
    res = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res.counts["candidates"] == 3 and res.counts["embedded"] == 3
    dry = indexer.prune(conn, inactive_files=True)
    assert dry == {"inactive_file_embeddings": 4, "dry_run": True}
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 11
    indexer.prune(conn, inactive_files=True, orphan_cache=True, dry_run=False)
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 7
    assert _count(conn, "SELECT count(*) FROM embedding_cache") == 7


def test_interrupted_run_keeps_completed_batches_and_resumes(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] A kill during batch 2 keeps batch 1
    (committed) and marks the run failed; the next run embeds only the rest."""
    _add_paper(conn, "2401.00001", _texts("a", 10))

    def crash(call_no, texts):
        if call_no == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        indexer.embed_chunks(conn, FakeEmbedder(fail=crash), CFG, log=lambda *_: None)
    with psycopg.connect(conn.info.dsn) as other:
        assert other.execute("SELECT count(*) FROM chunk_embeddings").fetchone()[0] == 4
        assert other.execute("SELECT status FROM embedding_runs").fetchone()[0] == "failed"
    emb = FakeEmbedder()
    res = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res.counts["candidates"] == 6 and res.counts["embedded"] == 6
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 10


def test_model_configuration_mismatch_is_refused(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] An embedder whose name, revision or
    dimensions differ from the set configuration writes nothing."""
    _add_paper(conn, "2401.00001", _texts("a", 3))
    with pytest.raises(ModelMismatchError):
        indexer.embed_chunks(conn, FakeEmbedder(dims=DIMS * 2), CFG, log=lambda *_: None)
    other = replace(CFG, model_revision="v2")
    with pytest.raises(ModelMismatchError):
        indexer.embed_chunks(conn, FakeEmbedder(), other, log=lambda *_: None)
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 0
    assert _count(conn, "SELECT count(*) FROM embedding_runs") == 0


def test_wrong_vectors_are_rejected_per_chunk(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] A model returning a non-normalised or
    NaN vector for one input stores the rest and records invalid_vector for that one."""
    _add_paper(conn, "2401.00001", _texts("a", 4))

    class Bad(FakeEmbedder):
        def embed(self, texts):
            v = super().embed(texts)
            for i, t in enumerate(texts):
                if "passage 2 " in t:
                    v[i] *= 3
            return v

    res = indexer.embed_chunks(conn, Bad(), CFG, log=lambda *_: None)
    assert res.counts["embedded"] == 3 and res.counts["invalid_vector"] == 1
    assert conn.execute("SELECT reason FROM embedding_failures").fetchone()[0] == "invalid_vector"
    res2 = indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=lambda *_: None)
    assert res2.counts["embedded"] == 1  # retried (not deterministic) and cleared
    assert _count(conn, "SELECT count(*) FROM embedding_failures") == 0


def test_rate_limits_and_transient_errors_are_retried(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] A rate limit is retried; an input that
    keeps failing is isolated and recorded as model_error without failing its batch."""
    _add_paper(conn, "2401.00001", _texts("a", 4))

    def flaky(call_no, texts):
        if call_no == 1:
            raise RateLimitError("slow down", retry_after=0)
        if any("passage 3 " in t for t in texts):
            raise RuntimeError("model crashed on this input")

    res = indexer.embed_chunks(conn, FakeEmbedder(fail=flaky), CFG, log=lambda *_: None)
    assert res.counts["embedded"] == 3 and res.counts["model_error"] == 1
    detail = conn.execute("SELECT detail FROM embedding_failures").fetchone()[0]
    assert "model crashed" in detail


def test_database_failures_are_retried_or_leave_committed_data_intact(conn, monkeypatch):
    """[integration, real PostgreSQL + fake embedder] A transient OperationalError on store
    is retried; a persistent one fails the run without corrupting committed batches."""
    _add_paper(conn, "2401.00001", _texts("a", 8))
    real = indexer._store_batch
    state = {"n": 0}

    def once(*a, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise psycopg.OperationalError("connection blip")
        return real(*a, **k)

    def retrying_store(conn_, set_id, dims, rows, attempts):
        for attempt in range(attempts):
            try:
                return once(conn_, set_id, dims, rows, attempts)
            except psycopg.OperationalError:
                if attempt == attempts - 1:
                    raise

    monkeypatch.setattr(indexer, "_store_batch", retrying_store)
    res = indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=lambda *_: None)
    assert res.counts["embedded"] == 8

    _add_paper(conn, "2401.00002", _texts("b", 8))
    calls = {"n": 0}

    def fail_second(*a, **k):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise psycopg.OperationalError("database went away")
        return real(*a, **k)

    monkeypatch.setattr(indexer, "_store_batch", fail_second)
    with pytest.raises(psycopg.OperationalError):
        indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=lambda *_: None)
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 12  # 8 + first batch of 4
    assert verify.check_storage(conn, 1)["checks"]  # still readable, constraints intact
    monkeypatch.setattr(indexer, "_store_batch", real)
    res3 = indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=lambda *_: None)
    assert res3.counts["embedded"] == 4


def test_store_batch_retries_transient_operational_error(conn, monkeypatch) -> None:
    """[integration, real PostgreSQL] `_store_batch` itself retries an OperationalError
    raised inside its transaction and then commits once."""
    _add_paper(conn, "2401.00001", _texts("a", 2))
    eset = indexer.ensure_set(conn, CFG)
    rows = [
        (
            {
                "id": cid,
                "file_sha": f,
                "chunker": "c",
                "content_sha": h,
                "input_sha": h,
                "tokens": 5,
            },
            np.eye(1, DIMS, i, dtype=np.float32)[0],
        )
        for i, (cid, f, h) in enumerate(
            conn.execute(
                "SELECT id, file_sha256, content_sha256 FROM chunks WHERE chunk_type <> 'parent'"
            ).fetchall()
        )
    ]
    original = conn.cursor
    state = {"n": 0}

    def flaky_cursor(*a, **k):
        state["n"] += 1
        if state["n"] == 1:
            raise psycopg.OperationalError("blip")
        return original(*a, **k)

    monkeypatch.setattr(conn, "cursor", flaky_cursor)
    monkeypatch.setattr(indexer.time, "sleep", lambda s: None)
    indexer._store_batch(conn, eset["id"], DIMS, rows, attempts=3)
    monkeypatch.setattr(conn, "cursor", original)
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 2
    assert _count(conn, "SELECT count(*) FROM embedding_cache") == 2


def test_new_model_builds_alongside_active_set_and_activation_is_gated(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] A second model (other dimensions) gets
    its own set; the active set is untouched until the new one is validated and activated."""
    _add_paper(conn, "2401.00001", _texts("a", 5))
    log = lambda *_: None  # noqa: E731
    a = indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=log)
    indexer.finalize_set(conn, a.set_id, CFG, verify.check_storage(conn, a.set_id), log=log)
    indexer.activate_set(conn, a.set_id)
    cfg_b = replace(CFG, model_name="fake-model-2", dimensions=12)
    b = indexer.embed_chunks(conn, FakeEmbedder(cfg_b), cfg_b, log=log)
    assert b.set_id != a.set_id
    with pytest.raises(indexer.SetStateError):  # not validated / no index yet
        indexer.activate_set(conn, b.set_id)
    status = dict(conn.execute("SELECT id, status FROM embedding_sets").fetchall())
    assert status == {a.set_id: "active", b.set_id: "building"}
    indexer.finalize_set(conn, b.set_id, cfg_b, verify.check_storage(conn, b.set_id), log=log)
    indexer.activate_set(conn, b.set_id)
    status = dict(conn.execute("SELECT id, status FROM embedding_sets").fetchall())
    assert status == {a.set_id: "retired", b.set_id: "active"}
    dims = dict(
        conn.execute(
            "SELECT embedding_set_id, min(vector_dims(embedding)) FROM chunk_embeddings GROUP BY 1"
        ).fetchall()
    )
    assert dims == {a.set_id: DIMS, b.set_id: 12}  # both kept, never mixed
    with pytest.raises(indexer.SetStateError):  # retired sets are not silently reused
        indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=log)
    indexer.activate_set(conn, a.set_id)  # explicit rollback to the previous model works
    pruned = indexer.prune(conn, retired_sets=True, dry_run=False)
    assert pruned["retired_sets"] == [b.set_id]
    assert _count(conn, "SELECT count(*) FROM chunk_embeddings") == 5


def test_storage_check_detects_stale_and_orphaned_records(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] Validation catches a chunk whose text
    changed after embedding and a child chunk without a valid parent."""
    _add_paper(conn, "2401.00001", _texts("a", 3))
    res = indexer.embed_chunks(conn, FakeEmbedder(), CFG, log=lambda *_: None)
    conn.execute(
        "UPDATE chunks SET content_sha256 = %s WHERE ordinal = 1 AND chunk_type <> 'parent'",
        ("f" * 64,),
    )
    conn.execute("UPDATE chunks SET parent_chunk_id = NULL WHERE ordinal = 2")
    rep = verify.check_storage(conn, res.set_id)
    bad = {c["name"]: c["value"] for c in rep["checks"] if not c["ok"]}
    assert bad["vectors whose chunk text or file changed (stale)"] == 1
    assert bad["child chunks without section or valid parent (orphaned)"] == 1


def test_paper_without_title_uses_section_path_only(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] No invented title in the input."""
    _add_paper(conn, "2401.00001", _texts("a", 1), title=False)
    emb = FakeEmbedder()
    indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert emb.embedded_texts[0].startswith("1 Intro\n\n")


# ---------------------------------------------------------------- real model


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        from rag_papers.index.config import BGE_SMALL_REVISION

        path = try_to_load_from_cache(
            "BAAI/bge-small-en-v1.5", "model.safetensors", revision=BGE_SMALL_REVISION
        )
        return isinstance(path, str)
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _model_cached(), reason="bge-small not in the local HF cache")
def test_real_bge_small_embedder_matches_configuration(monkeypatch) -> None:
    """[integration, real model] The pinned model loads offline, matches the configured
    dimensions/pooling/normalisation, and ranks a relevant passage above an unrelated one."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from rag_papers.index.embedder import SentenceTransformerEmbedder

    cfg = EmbeddingConfig()
    emb = SentenceTransformerEmbedder(cfg)
    passages = [
        "Reward hacking: the policy exploits flaws in the learned reward model.",
        "A recipe for baking sourdough bread with a long cold fermentation.",
    ]
    v = emb.embed(passages)
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert check_vectors(v, 2, 384, True, 1e-3) == [None, None]
    q = emb.embed([cfg.query_instruction + "How do policies exploit reward models?"])[0]
    assert float(v[0] @ q) > float(v[1] @ q)
    assert emb.count_tokens(["reward hacking"])[0] == 4  # [CLS] reward hacking [SEP]
    assert emb.count_tokens([]) == []  # the raw HF tokenizer raises on an empty batch
    with pytest.raises(ModelMismatchError):
        SentenceTransformerEmbedder(replace(cfg, dimensions=768))


def test_identical_inputs_across_batches_are_embedded_once(conn) -> None:
    """[integration, real PostgreSQL + fake embedder] Repeated boilerplate chunks (same
    title, path and text) in different batches share one embedding and one cache row."""
    texts = _texts("a", 5) + ["(Continued on next page)"] * 6 + _texts("b", 4)
    _add_paper(conn, "2401.00001", texts)
    emb = FakeEmbedder()
    res = indexer.embed_chunks(conn, emb, CFG, log=lambda *_: None)
    assert res.counts["embedded"] == 15 and res.counts["duplicate_inputs"] == 5
    assert sum("(Continued on next page)" in t for t in emb.embedded_texts) == 1
    assert _count(conn, "SELECT count(*) FROM embedding_cache") == 10
    rep = verify.check_storage(conn, res.set_id)
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
