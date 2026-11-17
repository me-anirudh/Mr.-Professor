"""Document discovery: walk the dataset, validate formats, hash, resolve identifiers,
detect exact duplicates. Never opens files for writing.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from rag_papers.ingest.config import SUPPORTED_TYPES
from rag_papers.ingest.models import SourceFile
from rag_papers.profiling.inventory import detect_type, parse_arxiv_dir, sha256_file

_ARXIV_IN_NAME = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?(?!\d)")
_SKIP_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


def resolve_document_id(rel_path: str) -> str | None:
    """arXiv ID from the parent directory name, else from the file name. None if neither."""
    parts = Path(rel_path).parts
    if len(parts) >= 2:
        arxiv_id, _ = parse_arxiv_dir(parts[-2])
        if arxiv_id:
            return arxiv_id
    m = _ARXIV_IN_NAME.search(Path(rel_path).stem)
    return m.group(1) if m else None


def discover(dataset_dir: Path) -> list[SourceFile]:
    """Every regular file under `dataset_dir` (recursive, symlinks not followed),
    sorted by path. Unsupported/corrupted files are returned with a status, not dropped."""
    found: list[SourceFile] = []
    for root, dirs, files in os.walk(dataset_dir, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            if name in _SKIP_NAMES:
                continue
            path = Path(root) / name
            rel = path.relative_to(dataset_dir).as_posix()
            ext = path.suffix.lower()
            try:
                size = path.stat().st_size
                with path.open("rb") as fh:
                    head = fh.read(1024)
                digest = sha256_file(path)
            except OSError as exc:
                found.append(
                    SourceFile(
                        rel,
                        str(path),
                        ext,
                        "unreadable",
                        None,
                        None,
                        resolve_document_id(rel),
                        "failed",
                        error=f"cannot read file: {exc}",
                    )
                )
                continue
            dtype = detect_type(head) if size else "empty"
            src = SourceFile(
                rel, str(path), ext, dtype, size, digest, resolve_document_id(rel), "discovered"
            )
            if dtype not in SUPPORTED_TYPES:
                src.status = "unsupported"
                src.error = f"unsupported file type '{dtype}' (extension '{ext}')"
            elif src.document_id is None:
                src.status = "no_identifier"
                src.error = "no arXiv identifier in directory or file name"
            found.append(src)
    _mark_duplicates(found)
    return found


def _mark_duplicates(files: list[SourceFile]) -> None:
    """Exact duplicates (same SHA-256) among supported files. The canonical copy is the
    first identified file in sort order (else the first file); every other copy becomes
    'duplicate' with `duplicate_of`, including copies that lack an identifier."""
    groups: dict[str, list[SourceFile]] = {}
    for f in files:
        if f.status in {"discovered", "no_identifier"} and f.sha256:
            groups.setdefault(f.sha256, []).append(f)
    for members in groups.values():
        if len(members) < 2:
            continue
        canonical = next((m for m in members if m.status == "discovered"), members[0])
        for m in members:
            if m is not canonical:
                m.status = "duplicate"
                m.duplicate_of = canonical.source_path
                m.error = f"exact duplicate of {canonical.source_path}"
