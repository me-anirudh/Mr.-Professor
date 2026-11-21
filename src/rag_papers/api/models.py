"""Request models. Response models are `rag_papers.generation.schema` (answers) plus the
small models below."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_papers.retrieval.types import Filters

Task = Literal[
    "qa", "summary", "methodology", "findings", "limitations", "comparison", "synthesis", "gaps"
]
ARXIV_ID = r"^\d{4}\.\d{4,5}$"


class FiltersIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arxiv_ids: list[str] = Field(default_factory=list, max_length=50)
    title: str | None = Field(None, max_length=300)
    authors: list[str] = Field(default_factory=list, max_length=20)
    year_from: int | None = Field(None, ge=1900, le=2100)
    year_to: int | None = Field(None, ge=1900, le=2100)
    doi: str | None = Field(None, max_length=200)
    research_domains: list[str] = Field(default_factory=list, max_length=20)
    categories: list[str] = Field(default_factory=list, max_length=20)
    keywords: list[str] = Field(default_factory=list, max_length=20)
    section_types: list[str] = Field(default_factory=list, max_length=10)
    section_path: str | None = Field(None, max_length=200)
    chunk_types: list[str] = Field(default_factory=list, max_length=10)
    exclude_chunk_types: list[str] | None = Field(None, max_length=10)
    min_page: int | None = Field(None, ge=1)

    def to_filters(self) -> Filters:
        d = self.model_dump()
        return Filters(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., max_length=4000, description="the research question")
    task: Task = "qa"
    paper_ids: list[str] = Field(default_factory=list, max_length=10)
    filters: FiltersIn | None = None
    conversation_id: str | None = None


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., max_length=4000)
    task: Task = "qa"
    paper_ids: list[str] = Field(default_factory=list, max_length=10)
    filters: FiltersIn | None = None


class SummaryIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field("", max_length=4000, description="optional focus")
    conversation_id: str | None = None


class CompareIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paper_ids: list[str] = Field(..., min_length=2, max_length=6)
    question: str = Field(
        "Compare the methodology, experimental setup, data and conclusions of these papers.",
        max_length=4000,
    )
    conversation_id: str | None = None


class SearchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=4000)
    filters: FiltersIn | None = None
    k: int = Field(10, ge=1, le=50)
    retrievers: list[Literal["dense", "bm25", "fts"]] | None = None
    max_per_paper: int | None = Field(None, ge=0, le=50)
    context: Literal["none", "neighbors", "parent"] | None = None


class ConversationIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(None, max_length=200)


class ConversationCreated(BaseModel):
    id: str
