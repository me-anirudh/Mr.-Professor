"""Phase 5 retrieval engine tests.

- [unit]: pure functions (tokenizer, acronym mining, fusion, dedupe, query rules, config).
- [integration, real PostgreSQL + bag-of-words embedder]: a throwaway pgserver database
  (PG 16.2 / pgvector 0.6.2) seeded with small papers; vectors are produced by the real
  Phase 4 indexer from a deterministic bag-of-words embedder, so dense similarity tracks
  word overlap and dense / BM25 / FTS / filters / fusion / context run for real.
- [integration, real model]: optional cross-encoder test, skipped when not cached.
Retrieval quality on the real corpus is measured by scripts/evaluate_retrieval.py.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import replace

import numpy as np
import pytest

from rag_papers.index import indexer, verify
from rag_papers.index.config import load_embedding_config
from rag_papers.index.inputs import sha256
from rag_papers.retrieval.config import RetrievalConfig, load_retrieval_config
from rag_papers.retrieval.fusion import cap_per_paper, dedupe, normalized_fuse, rrf_fuse
from rag_papers.retrieval.lexical import Tokenizer, mine_acronyms
from rag_papers.retrieval.query import classify_intent, decompose, expand_acronyms
from rag_papers.retrieval.types import Candidate, Filters, ScoredChunk

pgserver = pytest.importorskip("pgserver")
psycopg = pytest.importorskip("psycopg")

from rag_papers.db import migrate  # noqa: E402

DIMS = 64
ECFG = load_embedding_config(
    model_name="bow",
    model_revision="v1",
    dimensions=DIMS,
    batch_size=8,
    max_input_tokens=512,
    retry_base_seconds=0.0,
)


class BowEmbedder:
    """Bag-of-words vectors (hashed, L2-normalised): cosine similarity ~ word overlap."""

    name, revision, dimensions, max_input_tokens = "bow", "v1", DIMS, 512

    def count_tokens(self, texts):
        if not texts:
            raise IndexError("empty batch")
        return [len(t.split()) + 2 for t in texts]

    def embed(self, texts):
        out = np.zeros((len(texts), DIMS), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                if len(w) > 2 and w not in {"the", "and", "for", "with", "how", "does"}:
                    out[i, int(hashlib.sha256(w.encode()).hexdigest(), 16) % DIMS] += 1.0
            n = np.linalg.norm(out[i])
            out[i] = out[i] / n if n else np.eye(1, DIMS, 0, dtype=np.float32)[0]
        return out


# ---------------------------------------------------------------- unit


def test_tokenizer_keeps_technical_terms() -> None:
    """[unit]"""
    tok = Tokenizer(stemming=False)
    toks = tok("GPT-4 and Llama-2-7b use x_t; the RLHF loss (Eq. 3.5) with β")
    assert {"gpt-4", "gpt", "4", "llama-2-7b", "llama", "7b", "x_t", "rlhf", "3.5", "β"} <= set(
        toks
    )
    assert "the" not in toks and "and" not in toks
    stem = Tokenizer(stemming=True)
    assert stem("optimizing policies") == stem("optimized policy")
    assert "gpt-4" in stem("GPT-4 models")  # tokens with digits/joiners are never stemmed


def test_acronym_mining_requires_matching_initials_and_repetition() -> None:
    """[unit]"""
    texts = [
        "We use reinforcement learning from human feedback (RLHF) to train.",
        "Prior work on reinforcement learning from human feedback (RLHF) shows ...",
        "Direct Preference Optimization (DPO) is simple.",  # only once: rejected
        "We report the attack success rate (ASR) and attack success rate (ASR).",
        "a strange thing (XYZ) appears and another weird thing (XYZ)",  # initials mismatch
    ]
    acr = mine_acronyms(texts)
    assert acr["RLHF"] == "reinforcement learning from human feedback"
    assert acr["ASR"] == "attack success rate"
    assert "DPO" not in acr and "XYZ" not in acr
    text, added = expand_acronyms("Is RLHF stable?", acr)
    assert added == ["reinforcement learning from human feedback"] and text.endswith(added[0])
    assert expand_acronyms("RLHF (reinforcement learning from human feedback)", acr)[1] == []


def test_rrf_and_normalized_fusion() -> None:
    """[unit] RRF uses ranks only; weights scale contributions; ties are deterministic."""
    a = [ScoredChunk(1, 0.9, 1, "dense"), ScoredChunk(2, 0.8, 2, "dense")]
    b = [ScoredChunk(2, 12.0, 1, "bm25"), ScoredChunk(3, 5.0, 2, "bm25")]
    fused = rrf_fuse([a, b], k=60)
    assert [s.chunk_id for s in fused] == [2, 1, 3]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    # weight 0 on the keyword list: only dense ranks count -> chunk 1 first
    assert [s.chunk_id for s in rrf_fuse([a, b], k=60, weights=(1.0, 0.0))][:2] == [1, 2]
    norm = normalized_fuse([a, b])
    # min-max per list: 1 -> 1.0 + 0, 2 -> 0.0 + 1.0, 3 -> 0: tie on score and best rank (1),
    # broken by chunk id
    assert [s.chunk_id for s in norm] == [1, 2, 3] and norm[0].score == norm[1].score == 1.0
    assert [s.rank for s in fused] == [1, 2, 3]


def _cand(cid, paper, sha):
    return Candidate(cid, paper, "f", None, "s", "body", "body", 1, 1, "t", content_sha256=sha)


def test_dedupe_and_per_paper_cap() -> None:
    """[unit]"""
    c = [
        _cand(1, "A", "x"),
        _cand(2, "B", "y"),
        _cand(3, "C", "x"),
        _cand(4, "A", "z"),
        _cand(5, "A", "w"),
    ]
    d = dedupe(c)
    assert [x.chunk_id for x in d] == [1, 2, 4, 5] and d[0].duplicates == [3]
    assert [x.chunk_id for x in cap_per_paper(d, 2)] == [1, 2, 4]


def test_query_rules() -> None:
    """[unit] Intent classification and comparison decomposition."""
    assert classify_intent("How does DPO work?") == "method"
    assert classify_intent("What are the limitations of SAEs?") == "limitation"
    assert classify_intent("Which papers study sandbagging?") == "list"
    assert classify_intent("Compare DPO and PPO") == "comparison"
    assert decompose("Compare DPO and PPO in terms of stability") == (
        "DPO in terms of stability",
        "PPO in terms of stability",
    )
    assert decompose("weak-to-strong generalization vs scalable oversight") == (
        "weak-to-strong generalization",
        "scalable oversight",
    )
    assert decompose("How does DPO work?") == ()


def test_config_validation() -> None:
    """[unit]"""
    with pytest.raises(ValueError):
        load_retrieval_config(retrievers=("dense", "magic"))
    with pytest.raises(ValueError):
        load_retrieval_config(fusion="none")  # needs exactly one retriever
    with pytest.raises(ValueError):
        load_retrieval_config(weights=(1.0,))
    assert load_retrieval_config(k=3).k == 3


# ---------------------------------------------------------------- database fixture

PAPERS = {
    "2401.00001": {
        "title": "Direct Preference Optimization of Language Models",
        "authors": ["Ada Rafael", "Bo Smith"],
        "year": 2023,
        "domain": "cs.LG",
        "keywords": ["preference learning"],
        "sections": [
            (
                "abstract",
                "Abstract",
                [
                    "We propose direct preference optimization which trains "
                    "language models from human preferences without a reward model."
                ],
            ),
            (
                "body",
                "3 Method",
                [
                    "The method derives a closed-form policy from the KL "
                    "constrained reward objective.",
                    "The loss is a logistic regression on preference pairs.",
                    "Training is stable and needs no sampling from the policy.",
                ],
            ),
            (
                "references",
                "References",
                ["Christiano et al. 2017. Deep reinforcement learning from human preferences."],
            ),
        ],
    },
    "2401.00002": {
        "title": "Greedy Coordinate Gradient Attacks on Aligned Models",
        "authors": ["Carla Zou"],
        "year": 2024,
        "domain": "cs.CR",
        "keywords": [],
        "sections": [
            (
                "body",
                "2 Attack",
                [
                    "We optimise an adversarial suffix with greedy coordinate "
                    "gradient search over tokens.",
                    "The Zephyrnet-7b model is jailbroken by the suffix.",
                    "(Continued on next page)",
                ],
            ),
            ("appendix", "A Prompts", ["Appendix prompts used for the jailbreak evaluation."]),
        ],
    },
    "2401.00003": {
        "title": "Sparse Autoencoders for Interpretability",
        "authors": ["Dana Hubinger"],
        "year": 2025,
        "domain": "cs.LG",
        "keywords": [],
        "sections": [
            (
                "body",
                "1 Introduction",
                [
                    "Sparse autoencoders find interpretable features in "
                    "language model activations.",
                    "(Continued on next page)",
                ],
            ),
            (
                "body",
                "5 Limitations",
                ["A limitation is that features may not be causal for model behaviour."],
            ),
        ],
    },
}
TYPE_FOR = {
    "abstract": "abstract",
    "body": "body",
    "references": "reference",
    "appendix": "appendix",
}


def _seed(conn) -> None:
    for aid, p in PAPERS.items():
        sha = hashlib.sha256(aid.encode()).hexdigest()
        conn.execute("INSERT INTO documents (arxiv_id) VALUES (%s)", (aid,))
        for fld, val in (
            ("title", p["title"]),
            ("authors", p["authors"]),
            ("year", p["year"]),
            ("research_domain", p["domain"]),
            ("keywords", p["keywords"]),
        ):
            if val in ([], None):
                continue
            conn.execute(
                "INSERT INTO document_metadata (arxiv_id, field, source, value, confidence)"
                " VALUES (%s, %s, 'arxiv_registry', %s::jsonb, 'verified')",
                (aid, fld, psycopg.types.json.Jsonb(val).dumps(val) if False else _j(val)),
            )
        conn.execute(
            "INSERT INTO document_files (sha256, arxiv_id, source_path, size_bytes, page_count,"
            " pdf_class, chunker_version) VALUES (%s, %s, %s, 100, 9, 'digital', 'c1')",
            (sha, aid, f"{aid}/paper.pdf"),
        )
        conn.execute(
            "INSERT INTO source_files (source_path, sha256, extension, detected_type,"
            " document_id, status) VALUES (%s, %s, 'pdf', 'pdf', %s, 'processed')",
            (f"{aid}/paper.pdf", sha, aid),
        )
        ordinal = 0
        for si, (stype, heading, texts) in enumerate(p["sections"]):
            sec = conn.execute(
                "INSERT INTO sections (file_sha256, ordinal, level, heading, section_type,"
                " heading_source, page_start, page_end) VALUES (%s, %s, 1, %s, %s, 'outline',"
                " %s, %s) RETURNING id",
                (sha, si, heading, stype, si + 1, si + 2),
            ).fetchone()[0]
            parent = conn.execute(
                "INSERT INTO chunks (file_sha256, arxiv_id, section_id, ordinal, chunk_type,"
                " section_path, text, page_start, page_end, token_count, content_sha256)"
                " VALUES (%s, %s, %s, %s, 'parent', %s, %s, %s, %s, 60, %s) RETURNING id",
                (
                    sha,
                    aid,
                    sec,
                    ordinal,
                    heading,
                    " ".join(texts),
                    si + 1,
                    si + 2,
                    sha256(" ".join(texts)),
                ),
            ).fetchone()[0]
            ordinal += 1
            for t in texts:
                conn.execute(
                    "INSERT INTO chunks (file_sha256, arxiv_id, section_id, parent_chunk_id,"
                    " ordinal, chunk_type, section_path, text, page_start, page_end,"
                    " token_count, content_sha256) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s,"
                    " %s, 20, %s)",
                    (
                        sha,
                        aid,
                        sec,
                        parent,
                        ordinal,
                        TYPE_FOR[stype],
                        heading,
                        t,
                        si + 1,
                        si + 1,
                        sha256(t),
                    ),
                )
                ordinal += 1


def _j(v) -> str:
    import json

    return json.dumps(v)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="delete")
    yield srv
    srv.cleanup()


@pytest.fixture(scope="module")
def db(server, tmp_path_factory):
    name = f"ret_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server.get_uri(), autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}"')
    with psycopg.connect(server.get_uri().rsplit("/", 1)[0] + f"/{name}", autocommit=True) as c:
        migrate.apply(c)
        _seed(c)
        res = indexer.embed_chunks(c, BowEmbedder(), ECFG, log=lambda *_: None)
        indexer.finalize_set(
            c, res.set_id, ECFG, verify.check_storage(c, res.set_id), log=lambda *_: None
        )
        indexer.activate_set(c, res.set_id)
        yield c, tmp_path_factory.mktemp("bm25cache")


@pytest.fixture()
def pipe(db):
    from rag_papers.retrieval.pipeline import RetrievalPipeline

    conn, cache = db
    return RetrievalPipeline(
        conn, RetrievalConfig(k=5, max_per_paper=None), embedder=BowEmbedder(), cache_root=cache
    )


def _eligible(conn, where: str = "true", params=()) -> set[int]:
    return {
        r[0]
        for r in conn.execute(
            "SELECT c.id FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256"  # noqa: S608
            " AND f.is_active WHERE c.chunk_type NOT IN ('parent', 'reference',"
            f" 'template') AND {where}",  # test-only constant fragments
            params,
        )
    }


# ---------------------------------------------------------------- integration


def test_dense_checks_model_and_ranks_by_cosine(db, pipe) -> None:
    """[integration, real PostgreSQL + bag-of-words embedder]"""
    from rag_papers.index.embedder import ModelMismatchError
    from rag_papers.retrieval.dense import DenseRetriever

    conn, _ = db

    class Other(BowEmbedder):
        name = "different-model"

    with pytest.raises(ModelMismatchError):
        DenseRetriever(conn, Other())
    r = pipe.search(
        "sparse autoencoders interpretable features", retrievers=("dense",), fusion="none"
    )
    top = r.candidates[0]
    assert top.arxiv_id == "2401.00003" and "Sparse autoencoders" in top.text
    sims = [s.score for s in r.stages["dense"]]
    assert sims == sorted(sims, reverse=True) and all(-1 <= s <= 1 for s in sims)


def test_bm25_finds_exact_rare_terms_and_cache_round_trips(db, pipe, tmp_path) -> None:
    """[integration] An exact model name is found by keyword search; the cached index
    gives identical results and its fingerprint changes when a chunk changes."""
    from rag_papers.retrieval.filters import compile_filters
    from rag_papers.retrieval.lexical import BM25Index, BM25Retriever, corpus_fingerprint

    conn, _ = db
    r = pipe.search("Zephyrnet-7b", retrievers=("bm25",), fusion="none")
    assert "Zephyrnet-7b" in r.candidates[0].text and r.candidates[0].ranks["bm25"] == 1
    built = BM25Index.load_or_build(conn, tmp_path)
    loaded = BM25Index.load_or_build(conn, tmp_path)
    plan = compile_filters(conn, Filters(), RetrievalConfig().default_exclude_chunk_types)
    a = BM25Retriever(conn, built).search("greedy coordinate gradient suffix", 10, plan)
    b = BM25Retriever(conn, loaded).search("greedy coordinate gradient suffix", 10, plan)
    assert [(s.chunk_id, round(s.score, 6)) for s in a] == [
        (s.chunk_id, round(s.score, 6)) for s in b
    ]
    before = corpus_fingerprint(conn, True, built.tokenizer.name)
    with conn.transaction():
        conn.execute(
            "UPDATE chunks SET content_sha256 = %s WHERE id = (SELECT min(id) FROM"
            " chunks WHERE chunk_type = 'body')",
            ("0" * 64,),
        )
        assert corpus_fingerprint(conn, True, built.tokenizer.name) != before
        raise_rollback = psycopg.Rollback()
        raise raise_rollback


def test_fts_retriever_matches_terms(db, pipe) -> None:
    """[integration] PostgreSQL full-text search (comparison lexical backend)."""
    r = pipe.search("logistic regression preference pairs", retrievers=("fts",), fusion="none")
    assert r.candidates and "logistic regression" in r.candidates[0].text


@pytest.mark.parametrize(
    ("filters", "where", "params"),
    [
        (Filters(year_from=2024), "c.arxiv_id IN ('2401.00002', '2401.00003')", ()),
        (Filters(authors=("hubinger",)), "c.arxiv_id = '2401.00003'", ()),
        (Filters(research_domains=("cs.LG",)), "c.arxiv_id IN ('2401.00001', '2401.00003')", ()),
        (Filters(title="gradient"), "c.arxiv_id = '2401.00002'", ()),
        (Filters(keywords=("preference",)), "c.arxiv_id = '2401.00001'", ()),
        (
            Filters(year_from=2023, year_to=2024, research_domains=("cs.LG", "cs.CR")),
            "c.arxiv_id IN ('2401.00001', '2401.00002')",
            (),
        ),
        (Filters(section_path="limitations"), "c.section_path ILIKE '%%limitations%%'", ()),
        (
            Filters(arxiv_ids=("2401.00001",), section_types=("body",)),
            "c.arxiv_id = '2401.00001' AND c.chunk_type = 'body'",
            (),
        ),
    ],
)
def test_filters_return_exactly_the_matching_chunks(db, pipe, filters, where, params) -> None:
    """[integration] With k above the corpus size, dense and BM25 results under a filter
    are exactly the eligible chunks satisfying it (dense) / containing a query term (BM25):
    nothing outside the filter, nothing inside it lost."""
    conn, _ = db
    truth = _eligible(conn, where, params)
    r = pipe.search(
        "language models training features attack",
        filters,
        retrievers=("dense",),
        fusion="none",
        k=100,
        dense_k=100,
        dedupe=False,
    )
    assert {c.chunk_id for c in r.candidates} == truth
    rb = pipe.search(
        "language models training features attack suffix limitation loss",
        filters,
        retrievers=("bm25",),
        fusion="none",
        k=100,
        lexical_k=100,
        dedupe=False,
    )
    assert {c.chunk_id for c in rb.candidates} <= truth


def test_default_exclusions_and_explicit_inclusion(db, pipe) -> None:
    """[integration] References are excluded by default (appendices are kept) and can be
    requested explicitly."""
    r = pipe.search(
        "Christiano deep reinforcement learning human preferences", k=20, dense_k=50, lexical_k=50
    )
    assert all(c.chunk_type not in ("reference", "template") for c in r.candidates)
    ra = pipe.search("prompts jailbreak appendix", k=20)
    assert any(c.chunk_type == "appendix" for c in ra.candidates)
    r2 = pipe.search(
        "Christiano deep reinforcement learning human preferences",
        Filters(exclude_chunk_types=()),
        k=20,
    )
    assert any(c.chunk_type == "reference" for c in r2.candidates)
    r3 = pipe.search("prompts jailbreak", Filters(chunk_types=("appendix",)), k=20)
    assert r3.candidates and all(c.chunk_type == "appendix" for c in r3.candidates)


def test_hybrid_provenance_trace_and_dedupe(db, pipe) -> None:
    """[integration] Every result carries document/section/page provenance and the rank +
    raw score from each stage that found it; identical texts are collapsed."""
    conn, _ = db
    r = pipe.search("continued on next page sparse autoencoders gradient", k=10)
    texts = [c.text for c in r.candidates]
    assert texts.count("(Continued on next page)") == 1
    dup = next(c for c in r.candidates if c.text == "(Continued on next page)")
    assert len(dup.duplicates) == 1
    for c in r.candidates:
        row = conn.execute(
            "SELECT c.arxiv_id, c.page_start, c.page_end, c.section_path, c.text FROM chunks c"
            " WHERE c.id = %s",
            (c.chunk_id,),
        ).fetchone()
        assert (c.arxiv_id, c.page_start, c.page_end, c.section_path, c.text) == row
        assert c.title == PAPERS[c.arxiv_id]["title"] and c.section_type
        assert "fused" in c.ranks and ({"dense", "bm25"} & set(c.ranks))
        assert c.provenance()["pages"] == [c.page_start, c.page_end]
    assert [c.final_rank for c in r.candidates] == list(range(1, len(r.candidates) + 1))
    assert set(r.timings_ms) >= {"dense", "bm25", "fusion", "total"}


def test_query_processing_parses_filters_safely(db, pipe) -> None:
    """[integration] Author/ID/year phrases become filters only when they match the corpus;
    explicit filters win; the original question is preserved."""
    r = pipe.search("papers by Hubinger on interpretable features")
    assert r.query.filters.authors == ("Hubinger",) and r.query.intent in ("author", "list")
    assert r.query.text == "papers by Hubinger on interpretable features"
    assert {c.arxiv_id for c in r.candidates} == {"2401.00003"}
    r2 = pipe.search("papers by Nobodyknown on features")
    assert not r2.query.filters.authors and any("matches no author" in n for n in r2.query.notes)
    assert r2.candidates  # a misparsed name never empties the results
    r3 = pipe.search("what does 2401.00002 attack?")
    assert r3.query.filters.arxiv_ids == ("2401.00002",)
    assert {c.arxiv_id for c in r3.candidates} == {"2401.00002"}
    r4 = pipe.search("attacks published in 2024", Filters(year_from=2025))
    assert r4.query.filters.year_from == 2025 and r4.query.filters.year_to is None


def test_insufficient_results_and_empty_filters(db, pipe) -> None:
    """[integration] A filter that matches nothing returns no results and flags it."""
    r = pipe.search("anything", Filters(authors=("Nobodyknown",)))
    assert r.candidates == [] and r.insufficient and r.diagnostics["matched_papers"] == 0
    r2 = pipe.search(
        "chocolate cake recipe",
        insufficient_dense_below=0.5,
        insufficient_lexical_coverage_below=0.5,
    )
    assert r2.insufficient


def test_context_expansion_stays_in_section(db, pipe) -> None:
    """[integration] Neighbours come from the same section, nearest first, within budget;
    the hit's own rank and text are unchanged."""
    r = pipe.search("logistic regression preference pairs", k=1, context="neighbors")
    c = r.candidates[0]
    assert "logistic regression" in c.text and c.final_rank == 1
    ctx = c.context
    assert ctx["strategy"] == "neighbors" and len(ctx["chunk_ids"]) == 3
    assert "closed-form policy" in ctx["text"] and "needs no sampling" in ctx["text"]
    assert "We propose direct preference" not in ctx["text"]  # other section
    small = pipe.search("logistic regression preference pairs", k=1, context_max_tokens=20)
    assert small.candidates[0].context["chunk_ids"] == [c.chunk_id]
    parent = pipe.search("logistic regression preference pairs", k=1, context="parent")
    assert parent.candidates[0].context["strategy"] == "parent"


def test_comparison_decomposition_covers_both_sides(db, pipe) -> None:
    """[integration] 'A vs B' retrieves each side; both papers appear in the results."""
    r = pipe.search(
        "sparse autoencoders vs greedy coordinate gradient", k=4, decompose=True, max_per_paper=2
    )
    assert r.query.sub_queries and {"2401.00002", "2401.00003"} <= {
        c.arxiv_id for c in r.candidates
    }
    assert any(k.startswith("dense[sub") for k in r.stages)


def test_reranker_reorders_and_preserves_metadata(db) -> None:
    """[integration] A reranker (protocol) reorders candidates, keeps earlier scores."""
    from rag_papers.retrieval.pipeline import RetrievalPipeline

    conn, cache = db

    class ByLength:
        name = "by-length"

        def rerank(self, query, candidates, k):
            order = sorted(candidates, key=lambda c: -len(c.text))
            for i, c in enumerate(order, 1):
                c.scores["rerank"], c.ranks["rerank"] = float(len(c.text)), i
            return order[:k]

    p = RetrievalPipeline(
        conn,
        RetrievalConfig(k=5, max_per_paper=None),
        embedder=BowEmbedder(),
        cache_root=cache,
        reranker=ByLength(),
    )
    r = p.search("language models", rerank_model="by-length", rerank_depth=5)
    lens = [len(c.text) for c in r.candidates]
    assert lens == sorted(lens, reverse=True)
    assert all({"rerank", "fused"} <= set(c.ranks) for c in r.candidates)
    assert "rerank" in r.stages


def _cross_encoder_cached() -> bool:
    try:
        from huggingface_hub import scan_cache_dir

        return any(
            r.repo_id == "cross-encoder/ms-marco-MiniLM-L6-v2" for r in scan_cache_dir().repos
        )
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _cross_encoder_cached(), reason="MiniLM cross-encoder not cached")
def test_real_cross_encoder_ranks_relevant_passage_first(monkeypatch) -> None:
    """[integration, real model] The pinned MiniLM cross-encoder loads offline."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from rag_papers.retrieval.rerank import CrossEncoderReranker

    rr = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L6-v2")
    good = _cand(1, "A", "a")
    good.text = "Reward hacking is when a policy exploits flaws in the reward model."
    bad = _cand(2, "B", "b")
    bad.text = "Sourdough bread needs a long cold fermentation."
    out = rr.rerank("What is reward hacking?", [bad, good], 2)
    assert out[0].chunk_id == 1 and out[0].ranks["rerank"] == 1 and "rerank" in out[1].scores


def test_unused_imports_guard() -> None:
    """[unit] keep `replace` imported for parametrised configs."""
    assert replace(RetrievalConfig(), k=2).k == 2


def test_default_config_caps_results_per_paper(db) -> None:
    """[integration] The default config keeps at most 2 results per paper (evaluated
    default, docs/experiments/RETRIEVAL_EVALUATION.md); None removes the cap."""
    from collections import Counter

    from rag_papers.retrieval.pipeline import RetrievalPipeline

    conn, cache = db
    p = RetrievalPipeline(conn, RetrievalConfig(k=10), embedder=BowEmbedder(), cache_root=cache)
    assert RetrievalConfig().max_per_paper == 2
    q = "language models attacks features preferences"
    r = p.search(q)
    assert r.candidates and max(Counter(c.arxiv_id for c in r.candidates).values()) <= 2
    uncapped = p.search(q, max_per_paper=None)
    assert max(Counter(c.arxiv_id for c in uncapped.candidates).values()) > 1
    one = p.search(q, max_per_paper=1)
    assert sorted(c.arxiv_id for c in one.candidates) == sorted(
        {c.arxiv_id for c in uncapped.candidates}
    )
