"""Keyword retrieval: BM25 (bm25s) with a research-aware tokenizer, and PostgreSQL FTS.

Tokenizer `research/v1` (case-insensitive):
- tokens are runs of letters/digits joined by internal - _ . / (so "GPT-4", "Llama-2-7b",
  "x_t", "o1-preview", "3.5", "L2" survive as one token), Unicode-aware (Greek letters and
  accented names are kept);
- a joined token is also split into its parts ("gpt-4" -> "gpt-4", "gpt", "4") so "GPT 4"
  and "GPT-4" both match;
- English stopwords are removed (bm25s list); purely alphabetic tokens are optionally
  Snowball-stemmed (PyStemmer); tokens containing digits or joiners are never stemmed.
The index covers child chunks of active files (the same rows the dense index covers) and
is cached under DATA_DIR/retrieval/bm25/<fingerprint>/; the fingerprint hashes chunk ids,
content hashes, titles and tokenizer settings, so any corpus change rebuilds it.

`FTSRetriever` uses the existing `chunks.tsv` GIN index (english config, OR of query
lexemes, `ts_rank_cd`): no IDF, kept as a measured comparison (ARCHITECTURE §5.7).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rag_papers.retrieval.filters import FilterPlan
from rag_papers.retrieval.types import ScoredChunk

TOKENIZER_VERSION = "research/v1"
TOKEN = re.compile(r"[^\W_]+(?:[-_./'’][^\W_]+)*", re.UNICODE)
JOINERS = re.compile(r"[-_./'’]")


def _stopwords() -> frozenset[str]:
    from bm25s.stopwords import STOPWORDS_EN

    return frozenset(STOPWORDS_EN)


class Tokenizer:
    def __init__(self, stemming: bool = True):
        self.stemming = stemming
        self.stop = _stopwords()
        self._stem = None
        if stemming:
            import Stemmer

            self._stem = Stemmer.Stemmer("english").stemWord
        self.name = f"{TOKENIZER_VERSION}(stem={'on' if stemming else 'off'})"

    def __call__(self, text: str) -> list[str]:
        out: list[str] = []
        for m in TOKEN.finditer(text.casefold()):
            tok = m.group(0)
            pieces = [tok]
            if JOINERS.search(tok):
                pieces += [p for p in JOINERS.split(tok) if p]
            for p in pieces:
                if p in self.stop:
                    continue
                if self._stem and p.isalpha():
                    p = self._stem(p)
                out.append(p)
        return out


ACRONYM = re.compile(r"\(([A-Z][A-Za-z0-9]{1,9}?)s?\)")


CONNECTORS = frozenset(
    {
        "of",
        "from",
        "for",
        "the",
        "and",
        "to",
        "in",
        "on",
        "with",
        "a",
        "an",
        "by",
        "via",
        "at",
        "as",
    }
)


def _long_form(words: list[str], letters: list[str]) -> str | None:
    """Match acronym letters to word initials from the end, skipping connector words
    ("reinforcement learning from human feedback" -> RLHF); None if they don't match."""
    need = [ch.lower() for ch in letters]
    start = len(words)
    for w in reversed(words):
        if not need:
            break
        start -= 1
        if w.lower() in CONNECTORS and w[0].lower() != need[-1]:
            continue
        if w[0].lower() != need[-1]:
            return None
        need.pop()
    if need:
        return None
    return " ".join(w.lower() for w in words[start:])


def mine_acronyms(texts: list[str], min_count: int = 2) -> dict[str, str]:
    """'long form (ACR)' definitions found in the corpus itself. A long form is accepted
    when its word initials (connector words skipped) spell the acronym's letters, it occurs
    >= min_count times, and it is the majority expansion for that acronym."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for text in texts:
        for m in ACRONYM.finditer(text):
            acr = m.group(1)
            letters = [ch for ch in acr if ch.isalpha()]
            if len(letters) < 2 or sum(ch.isupper() for ch in acr) < 2:
                continue
            before = re.findall(r"[A-Za-z][A-Za-z\-]*", text[max(0, m.start() - 120) : m.start()])
            words = [w for part in before for w in part.split("-") if w]
            form = _long_form(words, letters)
            if form:
                counts[acr][form] += 1
    out = {}
    for acr, c in counts.items():
        (form, n), total = c.most_common(1)[0], sum(c.values())
        if n >= min_count and n / total >= 0.5:
            out[acr] = form
    return out


def corpus_fingerprint(conn, include_title: bool, tokenizer_name: str) -> str:
    row = conn.execute(
        "SELECT md5(string_agg(c.id::text || ':' || c.content_sha256, ',' ORDER BY c.id))"
        " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active"
        " WHERE c.chunk_type <> 'parent'"
    ).fetchone()
    titles = conn.execute(
        "SELECT md5(string_agg(arxiv_id || ':' || (value #>> '{}'), ',' ORDER BY arxiv_id))"
        " FROM document_metadata_resolved WHERE field = 'title'"
    ).fetchone()
    payload = f"{row[0]}|{titles[0]}|{include_title}|{tokenizer_name}"
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


class BM25Index:
    """bm25s index over child chunks of active files, with per-row arrays for masking."""

    def __init__(
        self,
        ids,
        chunk_types,
        file_shas,
        model,
        tokenizer: Tokenizer,
        acronyms: dict[str, str],
        fingerprint: str,
        include_title: bool,
    ):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.chunk_types = np.asarray(chunk_types)
        self.file_shas = np.asarray(file_shas)
        self.model = model
        self.tokenizer = tokenizer
        self.acronyms = acronyms
        self.fingerprint = fingerprint
        self.include_title = include_title
        self.vocab = set(model.vocab_dict) if hasattr(model, "vocab_dict") else set()
        self.row_of = {int(c): i for i, c in enumerate(self.ids)}

    @classmethod
    def load_or_build(
        cls,
        conn,
        cache_root: Path | None,
        stemming: bool = True,
        include_title: bool = True,
        log=lambda *_: None,
    ) -> BM25Index:
        import bm25s

        tok = Tokenizer(stemming)
        fp = corpus_fingerprint(conn, include_title, tok.name)
        cache = cache_root / fp if cache_root else None
        if cache and (cache / "meta.json").exists():
            meta = json.loads((cache / "meta.json").read_text("utf-8"))
            arrays = np.load(cache / "rows.npz", allow_pickle=False)
            model = bm25s.BM25.load(str(cache / "bm25"))
            log(f"bm25: loaded cached index {fp} ({len(arrays['ids'])} chunks)")
            return cls(
                arrays["ids"],
                arrays["chunk_types"],
                arrays["file_shas"],
                model,
                tok,
                meta["acronyms"],
                fp,
                include_title,
            )
        t0 = time.perf_counter()
        rows = conn.execute(
            "SELECT c.id, c.chunk_type, c.file_sha256, c.section_path, c.text,"
            " (SELECT m.value #>> '{}' FROM document_metadata_resolved m"
            "   WHERE m.arxiv_id = c.arxiv_id AND m.field = 'title')"
            " FROM chunks c JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active"
            " WHERE c.chunk_type <> 'parent' ORDER BY c.id"
        ).fetchall()
        docs = [
            (f"{title or ''} {path}\n{text}" if include_title else f"{path}\n{text}")
            for _, _, _, path, text, title in rows
        ]
        model = bm25s.BM25()  # lucene BM25, k1 = 1.5, b = 0.75 (bm25s defaults)
        model.index([tok(d) for d in docs], show_progress=False)
        acronyms = mine_acronyms([r[4] for r in rows])
        index = cls(
            [r[0] for r in rows],
            [r[1] for r in rows],
            [r[2] for r in rows],
            model,
            tok,
            acronyms,
            fp,
            include_title,
        )
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            model.save(str(cache / "bm25"))
            np.savez(
                cache / "rows.npz",
                ids=index.ids,
                chunk_types=index.chunk_types,
                file_shas=index.file_shas,
            )
            (cache / "meta.json").write_text(
                json.dumps(
                    {
                        "fingerprint": fp,
                        "tokenizer": tok.name,
                        "chunks": len(rows),
                        "include_title": include_title,
                        "acronyms": acronyms,
                    }
                ),
                "utf-8",
            )
        log(f"bm25: built index {fp} over {len(rows)} chunks in {time.perf_counter() - t0:.1f}s")
        return index

    def coverage(self, text: str) -> float:
        """Share of the query's tokens that occur anywhere in the indexed corpus."""
        toks = self.tokenizer(text)
        return sum(t in self.vocab for t in toks) / len(toks) if toks else 0.0


class BM25Retriever:
    name = "bm25"

    def __init__(self, conn, index: BM25Index):
        self.conn = conn
        self.index = index

    def _mask(self, plan: FilterPlan) -> np.ndarray:
        if plan.only_default_exclusions:
            return ~np.isin(self.index.chunk_types, list(plan.excluded_types))
        sql = f"SELECT c.id FROM chunks c WHERE {plan.chunk_where}"  # noqa: S608
        params = list(plan.params)
        if plan.file_shas is not None:
            sql += " AND c.file_sha256 = ANY(%s)"
            params.append(plan.file_shas)
        allowed = np.array([r[0] for r in self.conn.execute(sql, params)], dtype=np.int64)
        return np.isin(self.index.ids, allowed)

    def search(self, text: str, k: int, plan: FilterPlan) -> list[ScoredChunk]:
        if plan.file_shas is not None and not plan.file_shas:
            return []
        tokens = [t for t in self.index.tokenizer(text) if t in self.index.vocab]
        if not tokens:
            return []
        scores = self.index.model.get_scores(tokens)
        scores = np.where(self._mask(plan), scores, 0.0)
        n = int(min(k, np.count_nonzero(scores > 0)))
        if n == 0:
            return []
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.lexsort((self.index.ids[top], -scores[top]))]  # score desc, id asc
        return [
            ScoredChunk(int(self.index.ids[i]), float(scores[i]), r, self.name)
            for r, i in enumerate(top, 1)
        ]


class FTSRetriever:
    """PostgreSQL built-in full-text search (OR of query lexemes, ts_rank_cd)."""

    name = "fts"

    def __init__(self, conn):
        self.conn = conn

    def search(self, text: str, k: int, plan: FilterPlan) -> list[ScoredChunk]:
        if plan.file_shas is not None and not plan.file_shas:
            return []
        q = self.conn.execute(
            "SELECT nullif(replace(plainto_tsquery('english', %s)::text, ' & ', ' | '), '')",
            (text,),
        ).fetchone()[0]
        if not q:
            return []
        sql = (
            "SELECT c.id, ts_rank_cd(c.tsv, q) AS r FROM chunks c"  # noqa: S608
            " JOIN document_files f ON f.sha256 = c.file_sha256 AND f.is_active,"
            " to_tsquery('english', %s) q"
            f" WHERE c.tsv @@ q AND {plan.chunk_where}"
        )
        params: list = [q, *plan.params]
        if plan.file_shas is not None:
            sql += " AND c.file_sha256 = ANY(%s)"
            params.append(plan.file_shas)
        sql += " ORDER BY r DESC, c.id LIMIT %s"
        params.append(k)
        rows = self.conn.execute(sql, params).fetchall()
        return [ScoredChunk(cid, float(r), i, self.name) for i, (cid, r) in enumerate(rows, 1)]
