"""File-level inventory: discovery, type detection, hashing, validity, exact duplicates."""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

ARXIV_NEW_STYLE = re.compile(r"^(?P<id>\d{4}\.\d{4,5})(?:v(?P<version>\d+))?$")
_MAGIC = {
    b"%PDF-": "pdf",
    b"PK\x03\x04": "zip",
    b"\x1f\x8b": "gzip",
    b"<?xml": "xml",
    b"\x89PNG": "png",
    b"\xff\xd8\xff": "jpeg",
}


@dataclass
class FileRecord:
    rel_path: str
    parent_dir: str
    extension: str
    size_bytes: int
    sha256: str
    detected_type: str
    arxiv_id: str | None
    arxiv_dir_version: int | None
    has_eof_marker: bool | None = None
    pdf_version: str | None = None
    open_ok_pymupdf: bool | None = None
    open_ok_pypdf: bool | None = None
    page_count: int | None = None
    encrypted: bool | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def is_valid_pdf(self) -> bool:
        return (
            self.detected_type == "pdf"
            and bool(self.open_ok_pymupdf)
            and (self.page_count or 0) > 0
            and not self.encrypted
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_valid_pdf"] = self.is_valid_pdf
        return d


def detect_type(head: bytes) -> str:
    stripped = head.lstrip()
    for magic, name in _MAGIC.items():
        if stripped.startswith(magic):
            return name
    if b"%PDF-" in head[:1024]:  # PDF spec allows leading junk before the header
        return "pdf"
    return "unknown"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def parse_arxiv_dir(name: str) -> tuple[str | None, int | None]:
    m = ARXIV_NEW_STYLE.match(name)
    if not m:
        return None, None
    return m.group("id"), int(m.group("version")) if m.group("version") else None


def _check_pdf(path: Path, rec: FileRecord) -> None:
    import pymupdf
    import pypdf

    with path.open("rb") as fh:
        head = fh.read(16)
        fh.seek(max(0, rec.size_bytes - 2048))
        tail = fh.read()
    m = re.match(rb"\s*%PDF-(\d\.\d)", head)
    rec.pdf_version = m.group(1).decode() if m else None
    rec.has_eof_marker = b"%%EOF" in tail
    try:
        with pymupdf.open(path) as doc:  # read-only open
            rec.open_ok_pymupdf = True
            rec.encrypted = bool(doc.needs_pass)
            rec.page_count = doc.page_count
    except Exception as exc:  # noqa: BLE001 - record any parser failure
        rec.open_ok_pymupdf = False
        rec.errors.append(f"pymupdf: {type(exc).__name__}: {exc}")
    try:
        reader = pypdf.PdfReader(str(path), strict=False)
        n = len(reader.pages)
        rec.open_ok_pypdf = True
        if rec.page_count is not None and n != rec.page_count:
            rec.errors.append(f"page count disagreement: pymupdf={rec.page_count} pypdf={n}")
    except Exception as exc:  # noqa: BLE001
        rec.open_ok_pypdf = False
        rec.errors.append(f"pypdf: {type(exc).__name__}: {exc}")


def discover(dataset_dir: Path) -> list[FileRecord]:
    """Walk the dataset (no symlink following) and build one record per file."""
    records: list[FileRecord] = []
    for root, dirs, files in os.walk(dataset_dir, followlinks=False):
        dirs.sort()
        for fname in sorted(files):
            path = Path(root) / fname
            rel = path.relative_to(dataset_dir).as_posix()
            with path.open("rb") as fh:
                head = fh.read(1024)
            parent = path.parent.name if path.parent != dataset_dir else ""
            arxiv_id, version = parse_arxiv_dir(parent)
            rec = FileRecord(
                rel_path=rel,
                parent_dir=parent,
                extension=path.suffix.lower(),
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
                detected_type=detect_type(head),
                arxiv_id=arxiv_id,
                arxiv_dir_version=version,
            )
            if rec.detected_type == "pdf":
                _check_pdf(path, rec)
            elif rec.extension == ".pdf":
                rec.errors.append("has .pdf extension but no PDF header")
            records.append(rec)
    return records


def exact_duplicate_groups(records: list[FileRecord]) -> list[list[str]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_hash[r.sha256].append(r.rel_path)
    return sorted(sorted(paths) for paths in by_hash.values() if len(paths) > 1)


def summarize(records: list[FileRecord], dataset_dir: Path) -> dict:
    sizes = sorted(r.size_bytes for r in records)
    dirs = Counter(r.parent_dir for r in records)
    subdirs = [p for p in dataset_dir.iterdir() if p.is_dir()]
    empty_dirs = sorted(p.name for p in subdirs if not any(p.iterdir()))
    files_per_dir = Counter(dirs.values())
    return {
        "dataset_dir": str(dataset_dir),
        "total_files": len(records),
        "total_bytes": sum(sizes),
        "extensions": dict(Counter(r.extension or "<none>" for r in records)),
        "detected_types": dict(Counter(r.detected_type for r in records)),
        "valid_pdfs": sum(r.is_valid_pdf for r in records),
        "invalid_or_unreadable": [r.rel_path for r in records if not r.is_valid_pdf],
        "files_with_errors": {r.rel_path: r.errors for r in records if r.errors},
        "missing_eof_marker": [r.rel_path for r in records if r.has_eof_marker is False],
        "pdf_versions": dict(Counter(r.pdf_version for r in records if r.pdf_version)),
        "size_bytes": {
            "min": sizes[0] if sizes else 0,
            "median": sizes[len(sizes) // 2] if sizes else 0,
            "max": sizes[-1] if sizes else 0,
        },
        "top_level_subdirs": len(subdirs),
        "empty_subdirs": empty_dirs,
        "files_at_root": dirs.get("", 0),
        "files_per_dir_histogram": {str(k): v for k, v in sorted(files_per_dir.items())},
        "dirs_matching_arxiv_id": sum(1 for p in subdirs if parse_arxiv_dir(p.name)[0]),
        "dirs_not_matching_arxiv_id": sorted(
            p.name for p in subdirs if not parse_arxiv_dir(p.name)[0]
        ),
        "distinct_arxiv_ids": len({r.arxiv_id for r in records if r.arxiv_id}),
        "exact_duplicate_groups": exact_duplicate_groups(records),
    }
