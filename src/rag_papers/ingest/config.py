"""Ingestion configuration and versions.

`PARSER_VERSION` covers discovery, extraction, normalisation, structuring and metadata;
`CHUNKER_VERSION` covers chunking. Both, plus a hash of the effective configuration, are
stored per file; when any differs from the stored values the file is reprocessed.
Bump the version when the code's *output* changes; config changes are caught by the hash.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

PARSER_VERSION = "1.0.1"
CHUNKER_VERSION = "1.0.1"
SUPPORTED_TYPES = {"pdf"}  # detected (magic-byte) types the pipeline can process


@dataclass(frozen=True)
class GateConfig:
    """Per-page extraction quality gate (ARCHITECTURE.md §6, DR-2)."""

    min_structured_ratio: float = 0.5  # structured chars / plain chars
    max_single_char_line_ratio: float = 0.5  # glyph-by-glyph fragmentation
    max_garbage_ratio: float = 0.01  # U+FFFD, private-use, control chars
    min_text_chars: int = 50  # below this a page has no usable text layer
    # Near-empty text layer + images covering >= this share => OCR candidate. 0.1, not 0.5:
    # the corpus's figure-only pages have 38-45 % coverage (raster figures with margins).
    min_image_coverage: float = 0.1


@dataclass(frozen=True)
class ChunkConfig:
    target_tokens: int = 300  # child chunks are packed up to this size
    max_tokens: int = 400  # hard ceiling (embedding model limit is 512)
    min_tokens: int = 40  # smaller trailing pieces merge into the previous chunk
    # 0 by the chunking experiment (docs/experiments/CHUNKING_EXPERIMENT.md): fewer split pieces.
    overlap_sentences: int = 0  # sentences repeated at the start of a split continuation
    parent_max_tokens: int = 1500  # section-level context units
    tokenizer: str = "BAAI/bge-small-en-v1.5"  # counts tokens as the embedding model will


@dataclass(frozen=True)
class IngestConfig:
    gate: GateConfig = field(default_factory=GateConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    ocr_enabled: bool = True
    ocr_dpi: int = 150
    tables_enabled: bool = True
    workers: int = 0  # 0 = number of CPUs (capped at 8)
    batch_size: int = 8
    max_attempts: int = 3
    offline_metadata: bool = False  # True = use only the cached arXiv registry

    def parser_hash(self) -> str:
        """Hash of settings that change parser output (not runtime-only settings)."""
        payload = {
            "gate": asdict(self.gate),
            "ocr_enabled": self.ocr_enabled,
            "ocr_dpi": self.ocr_dpi,
            "tables_enabled": self.tables_enabled,
        }
        return _hash(payload)

    def chunker_hash(self) -> str:
        return _hash(asdict(self.chunk))

    def config_hash(self) -> str:
        return _hash({"parser": self.parser_hash(), "chunker": self.chunker_hash()})

    def parser_version_tag(self) -> str:
        return f"{PARSER_VERSION}+{self.parser_hash()}"

    def chunker_version_tag(self) -> str:
        return f"{CHUNKER_VERSION}+{self.chunker_hash()}"


def _hash(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


def load_ingest_config(path: Path | None = None, **overrides) -> IngestConfig:
    """Defaults, then an optional TOML file ([gate], [chunk] tables + top-level keys),
    then keyword overrides (e.g. from CLI flags). Unknown keys are errors."""
    cfg = IngestConfig()
    if path is not None:
        data = tomllib.loads(Path(path).read_text("utf-8"))
        gate = _apply(GateConfig(), data.pop("gate", {}), "gate")
        chunk = _apply(ChunkConfig(), data.pop("chunk", {}), "chunk")
        cfg = _apply(replace(cfg, gate=gate, chunk=chunk), data, "ingest")
    cfg = _apply(cfg, {k: v for k, v in overrides.items() if v is not None}, "override")
    _validate(cfg)
    return cfg


def _apply(obj, values: dict, where: str):
    known = {f.name for f in fields(obj)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {where} setting(s): {sorted(unknown)}")
    return replace(obj, **values)


def _validate(cfg: IngestConfig) -> None:
    c = cfg.chunk
    if not 0 < c.min_tokens < c.target_tokens <= c.max_tokens <= 512:
        raise ValueError("require 0 < min_tokens < target_tokens <= max_tokens <= 512")
    if c.parent_max_tokens < c.max_tokens:
        raise ValueError("parent_max_tokens must be >= max_tokens")
    if c.overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    if cfg.max_attempts < 1 or cfg.batch_size < 1 or cfg.workers < 0:
        raise ValueError("max_attempts and batch_size must be >= 1; workers >= 0")
