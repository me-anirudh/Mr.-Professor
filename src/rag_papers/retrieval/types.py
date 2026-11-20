"""Retrieval data types (ARCHITECTURE §16: Query, ScoredChunk, Context)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Filters:
    """Metadata filters. Fields combine with AND; list values within a field with OR.

    Paper-level fields use the resolved metadata (`document_metadata_resolved`): a paper
    lacking a field never matches a filter on that field (reported as `filter_coverage`).
    """

    arxiv_ids: tuple[str, ...] = ()
    title: str | None = None  # case-insensitive substring of the resolved title
    authors: tuple[str, ...] = ()  # case-insensitive substring of any author name
    year_from: int | None = None
    year_to: int | None = None
    doi: str | None = None
    research_domains: tuple[str, ...] = ()  # arXiv primary category, e.g. 'cs.CL'
    categories: tuple[str, ...] = ()  # any arXiv category
    keywords: tuple[str, ...] = ()  # case-insensitive substring of any keyword
    section_types: tuple[str, ...] = ()  # body, abstract, appendix, references, ...
    section_path: str | None = None  # case-insensitive substring of the section path
    chunk_types: tuple[str, ...] = ()  # restrict to these chunk types
    exclude_chunk_types: tuple[str, ...] | None = None  # None = configured default
    min_page: int | None = None  # chunks starting on or after this page

    def paper_level(self) -> bool:
        return bool(
            self.arxiv_ids
            or self.title
            or self.authors
            or self.year_from
            or self.year_to
            or self.doi
            or self.research_domains
            or self.categories
            or self.keywords
        )


@dataclass
class Query:
    text: str  # the original question, always kept
    filters: Filters = field(default_factory=Filters)
    intent: str = "general"
    rewritten: str | None = None  # search text with parsed filter phrases removed
    lexical_text: str | None = None  # text for keyword search (e.g. with expansions)
    sub_queries: tuple[str, ...] = ()  # decomposition (comparison questions)
    notes: list[str] = field(default_factory=list)  # what query processing did

    @property
    def search(self) -> str:
        return self.rewritten or self.text

    @property
    def lexical(self) -> str:
        return self.lexical_text or self.search


@dataclass
class ScoredChunk:
    """One retriever's or stage's view of a chunk."""

    chunk_id: int
    score: float  # raw score of the producing method (cosine similarity, BM25, RRF...)
    rank: int  # 1-based rank within that method's list
    method: str


@dataclass
class Candidate:
    """A retrieved chunk with provenance and the trace of every stage that ranked it."""

    chunk_id: int
    arxiv_id: str
    file_sha256: str
    title: str | None
    section_path: str
    section_type: str | None
    chunk_type: str
    page_start: int
    page_end: int
    text: str
    parent_chunk_id: int | None = None
    ordinal: int = 0
    section_id: int | None = None
    content_sha256: str = ""
    year: int | None = None
    authors: tuple[str, ...] = ()
    scores: dict[str, float] = field(default_factory=dict)  # method -> raw score
    ranks: dict[str, int] = field(default_factory=dict)  # method -> rank in that list
    final_rank: int = 0
    duplicates: list[int] = field(default_factory=list)  # chunk ids collapsed into this one
    context: dict | None = None  # expansion: text, chunk ids, pages, tokens, strategy

    def provenance(self) -> dict:
        return {
            "arxiv_id": self.arxiv_id,
            "title": self.title,
            "file_sha256": self.file_sha256,
            "section": self.section_path,
            "section_type": self.section_type,
            "pages": [self.page_start, self.page_end],
            "chunk_id": self.chunk_id,
            "chunk_type": self.chunk_type,
        }


@dataclass
class RetrievalResult:
    query: Query
    candidates: list[Candidate]
    stages: dict[str, list[ScoredChunk]] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    insufficient: bool = False  # heuristic: evidence for the query looks weak/absent
