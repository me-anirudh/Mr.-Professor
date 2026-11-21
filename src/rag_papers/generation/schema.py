"""Response models (pydantic): the structured answer the orchestrator returns and the API
serves. Citations carry everything a frontend needs to render a clickable reference
(paper, version, section, pages, chunk ids, supporting passage)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["answered", "partial", "insufficient", "refused", "error"]
ClaimKind = Literal[
    "evidence", "inference", "conflict", "stated_gap", "inferred_gap", "uncited", "meta"
]
Support = Literal["supported", "weak", "unsupported", "invalid_citation", "not_checked"]


class CitationOut(BaseModel):
    citation_id: str = Field(description="C1, C2, ... unique within the answer")
    evidence_id: str = Field(description="reference id of the evidence unit (E1, ...)")
    source_id: str = Field(description="arxiv:<id>v<version>#chunk=<hit chunk id>")
    arxiv_id: str
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    version: int | None
    section: str
    page_start: int
    page_end: int
    page_precision: Literal["block", "chunk"] = Field(
        description="block: page of the matching parser block; chunk: the chunk's page range"
    )
    chunk_ids: list[int]
    cited_text: str = Field(description="the supporting passage, as stored")
    links: dict[str, str] = Field(default_factory=dict)


class InvalidCitation(BaseModel):
    claim_index: int
    problems: list[str]
    cited_text: str


class ClaimOut(BaseModel):
    index: int
    text: str
    kind: ClaimKind
    citation_ids: list[str]
    support: Support
    support_score: float | None = Field(
        None, description="lexical overlap of claim terms with cited passages (0-1)"
    )
    missing_numbers: list[str] = Field(default_factory=list)


class PassageOut(BaseModel):
    text: str
    chunk_id: int
    page_start: int
    page_end: int
    page_precision: Literal["block", "chunk"]


class EvidenceOut(BaseModel):
    ref_id: str
    source_id: str
    arxiv_id: str
    title: str
    authors: list[str]
    year: int | None
    doi: str | None
    version: int | None
    section: str
    section_type: str | None
    chunk_type: str
    page_start: int
    page_end: int
    hit_chunk_id: int
    chunk_ids: list[int]
    final_rank: int | None
    passages: list[PassageOut]
    missing_metadata: list[str]


class ValidationSummary(BaseModel):
    format_ok: bool
    format_errors: list[str]
    citations_total: int
    citations_valid: int
    invalid_citations: list[InvalidCitation]
    claims_total: int
    supported: int
    weak: int
    unsupported: int
    uncited: int
    inference: int
    grounded: bool = Field(
        description="format ok, >= 1 supported claim, no invalid citations, no uncited or "
        "unsupported claims. A heuristic, not proof of correctness."
    )


class AnswerOut(BaseModel):
    message_id: int | None = None
    conversation_id: str | None = None
    question: str
    standalone_question: str
    task: str
    status: Status
    answer: str
    uncertainty: str | None = None
    claims: list[ClaimOut] = Field(default_factory=list)
    citations: list[CitationOut] = Field(default_factory=list)
    evidence: list[EvidenceOut] = Field(default_factory=list)
    validation: ValidationSummary | None = None
    warnings: list[str] = Field(default_factory=list)
    retrieval: dict = Field(default_factory=dict)
    generation: dict = Field(default_factory=dict)
    timings_ms: dict = Field(default_factory=dict)
