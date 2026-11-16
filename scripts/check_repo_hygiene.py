"""Fail if staged/tracked files include secrets, datasets, or large binaries.

Usage:
    python scripts/check_repo_hygiene.py            # checks the index (staged + tracked files)
    python scripts/check_repo_hygiene.py --repo DIR # check another repository

Exit code 0 = clean, 1 = violations found, 2 = not a git repository.
Run before every commit. Standard library only, so it works before any
project dependencies are installed.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

MAX_FILE_BYTES = 1_000_000  # 1 MB: anything larger needs an explicit decision.

FORBIDDEN_SUFFIXES = {
    # documents / datasets
    ".pdf",
    ".djvu",
    ".epub",
    ".parquet",
    # databases / indexes
    ".db",
    ".sqlite",
    ".sqlite3",
    ".duckdb",
    ".faiss",
    ".index",
    ".lance",
    ".hnsw",
    ".annoy",
    # model weights
    ".bin",
    ".safetensors",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".gguf",
    ".ggml",
    ".h5",
    # key material
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}

FORBIDDEN_DIR_PARTS = {".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"}

ALLOWED_ENV_FILES = {".env.example"}

# Patterns for high-confidence secret formats. Kept specific to avoid noise.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("OpenAI-style API key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    # KEY/SECRET/TOKEN/PASSWORD assigned a non-placeholder literal of 16+ chars.
    (
        "Hard-coded credential assignment",
        re.compile(
            r"(?i)\b[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD)\b\s*[:=]\s*"
            r"['\"]?(?!<)[A-Za-z0-9_\-/+=]{16,}"
        ),
    ),
]


def list_index_files(repo: Path) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "--cached", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def read_index_blob(repo: Path, path: str) -> bytes:
    """Read the staged content (not the working-tree content) of a file."""
    return subprocess.run(
        ["git", "-C", str(repo), "show", f":{path}"],
        check=True,
        capture_output=True,
    ).stdout


def check_path(path: str) -> list[str]:
    problems: list[str] = []
    p = PurePosixPath(path)
    name = p.name
    if name.startswith(".env") and name not in ALLOWED_ENV_FILES:
        problems.append("environment file must not be committed")
    if p.suffix.lower() in FORBIDDEN_SUFFIXES:
        problems.append(f"forbidden file type '{p.suffix}'")
    if FORBIDDEN_DIR_PARTS.intersection(p.parts[:-1]):
        problems.append("file inside an environment/cache directory")
    if p.parts and p.parts[0] == "data" and path != "data/README.md":
        problems.append("generated data under data/ must not be committed")
    return problems


def check_content(blob: bytes) -> list[str]:
    problems: list[str] = []
    if len(blob) > MAX_FILE_BYTES:
        problems.append(f"file is {len(blob):,} bytes (> {MAX_FILE_BYTES:,})")
    if b"\0" in blob[:8000]:
        return problems  # binary: skip text secret scan
    text = blob.decode("utf-8", errors="replace")
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            problems.append(f"possible secret: {label}")
    return problems


def scan(repo: Path) -> dict[str, list[str]]:
    findings: dict[str, list[str]] = {}
    for path in list_index_files(repo):
        problems = check_path(path) + check_content(read_index_blob(repo, path))
        if problems:
            findings[path] = problems
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        findings = scan(args.repo)
    except subprocess.CalledProcessError as exc:
        print(f"error: git failed: {exc.stderr.decode(errors='replace').strip()}", file=sys.stderr)
        return 2
    if not findings:
        print("repo hygiene: OK (no secrets, datasets, or large binaries in the index)")
        return 0
    print("repo hygiene: VIOLATIONS FOUND", file=sys.stderr)
    for path, problems in sorted(findings.items()):
        for problem in problems:
            print(f"  {path}: {problem}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
