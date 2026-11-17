"""In-memory data model passed between ingestion stages (database-independent)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class IngestWarning:
    stage: str
    code: str
    message: str
    severity: str = "warning"  # info | warning | error
    page_number: int | None = None


@dataclass
class SourceFile:
    """One file found by discovery (supported or not)."""

    source_path: str  # relative to the dataset root, '/' separators
    abs_path: str
    extension: str
    detected_type: str
    size_bytes: int | None
    sha256: str | None
    document_id: str | None  # arXiv ID when resolvable
    status: str  # discovered | unsupported | failed | duplicate | no_identifier
    duplicate_of: str | None = None
    error: str | None = None


@dataclass
class Block:
    """A layout block in reading order. `doc_ordinal` is assigned when the document is
    assembled; `text` is filled by normalisation (raw_text is never modified)."""

    page_number: int
    raw_text: str
    block_type: str = "paragraph"
    extractor: str = "pymupdf-dict"
    bbox: tuple[float, float, float, float] | None = None
    font_size: float | None = None
    is_bold: bool = False
    is_italic: bool = False
    math_ratio: float = 0.0
    mono_ratio: float = 0.0
    rotated: bool = False
    doc_ordinal: int = -1
    text: str = ""
    section_index: int | None = None  # index into ExtractedDocument.sections
    heading_level: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class PageInfo:
    page_number: int
    width: float
    height: float
    extractor: str
    plain_chars: int
    structured_chars: int
    single_char_line_ratio: float
    garbage_ratio: float
    image_coverage: float
    page_class: str  # text | image_only | blank_or_minimal
    gate_passed: bool
    raw_text: str
    clean_text: str = ""


@dataclass
class Section:
    index: int
    heading: str
    level: int  # 0 = synthetic root-level (front matter), 1.. = heading depth
    # front_matter | abstract | body | references | appendix | acknowledgments | template
    section_type: str
    heading_source: str  # outline | font_heuristic | synthetic
    parent_index: int | None
    page_start: int
    page_end: int
    path: str = ""  # 'Introduction > Motivation'


@dataclass
class Chunk:
    ordinal: int
    chunk_type: str
    text: str
    section_index: int | None
    section_path: str
    page_start: int
    page_end: int
    block_start: int
    block_end: int
    token_count: int
    parent_ordinal: int | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class MetadataValue:
    field: str
    value: object
    source: str  # arxiv_registry | pdf_info | pdf_text | derived
    confidence: str  # verified | high | medium | low
    note: str | None = None


@dataclass
class ExtractedDocument:
    source: SourceFile
    page_count: int
    pdf_class: str
    pages: list[PageInfo]
    blocks: list[Block]
    outline: list[tuple[int, str, int]]  # (level, title, page)
    pdf_info: dict
    sections: list[Section] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    metadata: list[MetadataValue] = field(default_factory=list)
    ingested_version: int | None = None
    warnings: list[IngestWarning] = field(default_factory=list)
