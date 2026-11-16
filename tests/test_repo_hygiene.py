"""Tests for scripts/check_repo_hygiene.py and the repository's .gitignore."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "check_repo_hygiene.py"

_spec = importlib.util.spec_from_file_location("check_repo_hygiene", SCRIPT)
assert _spec and _spec.loader
hygiene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hygiene)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    return tmp_path


def _stage(repo: Path, rel: str, content: bytes | str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode() if isinstance(content, str) else content)
    _git(repo, "add", "-f", rel)


def test_clean_repo_passes(repo: Path) -> None:
    _stage(repo, "src/app.py", "print('hello')\n")
    _stage(repo, ".env.example", "ANTHROPIC_API_KEY=\nDATASET_DIR=<absolute path>\n")
    _stage(repo, "data/README.md", "# data\n")
    assert hygiene.scan(repo) == {}
    assert hygiene.main(["--repo", str(repo)]) == 0


@pytest.mark.parametrize(
    "rel",
    [
        ".env",
        "config/.env.local",
        "papers/1606.06565/paper.pdf",
        "models/w.safetensors",
        "store/index.faiss",
        "app.sqlite3",
        ".venv/lib/x.py",
        "data/chunks.jsonl",
    ],
)
def test_forbidden_paths_are_flagged(repo: Path, rel: str) -> None:
    _stage(repo, rel, "x\n")
    assert rel in hygiene.scan(repo)
    assert hygiene.main(["--repo", str(repo)]) == 1


@pytest.mark.parametrize(
    "content",
    [
        "key = 'sk-ant-api03-" + "a" * 40 + "'\n",
        "AWS=AKIA" + "ABCDEFGHIJKLMNOP" + "\n",
        # Fake secrets are split so this file does not itself trip the scanner.
        "-----BEGIN RSA " + "PRIVATE KEY-----\n",
        "ANTHROPIC_API_KEY=" + "abcdefghijklmnop1234\n",
        "token: ghp_" + "b" * 36 + "\n",
    ],
)
def test_secret_content_is_flagged(repo: Path, content: str) -> None:
    _stage(repo, "src/settings.py", content)
    findings = hygiene.scan(repo)
    assert any("possible secret" in p for p in findings.get("src/settings.py", []))


def test_placeholder_values_are_not_flagged(repo: Path) -> None:
    _stage(repo, "src/settings.py", "API_KEY = <your key here>\nTOKEN=\n")
    assert hygiene.scan(repo) == {}


def test_large_file_is_flagged(repo: Path) -> None:
    _stage(repo, "big.txt", b"a" * (hygiene.MAX_FILE_BYTES + 1))
    assert any("bytes" in p for p in hygiene.scan(repo)["big.txt"])


def test_staged_content_is_checked_not_working_tree(repo: Path) -> None:
    _stage(repo, "src/settings.py", "ANTHROPIC_API_KEY=" + "abcdefghijklmnop1234\n")
    (repo / "src/settings.py").write_text("clean = True\n")  # unstaged fix
    assert "src/settings.py" in hygiene.scan(repo)


@pytest.mark.parametrize(
    ("rel", "ignored"),
    [
        (".env", True),
        (".env.production", True),
        (".env.example", False),
        ("data/raw/x.txt", True),
        ("data/README.md", False),
        ("papers/x/paper.pdf", True),
        ("models/w.bin", True),
        ("src/rag_papers/models/schema.py", False),
        ("src/rag_papers/logs.py", False),
        (".venv/x", True),
        ("chroma/x", True),
        ("app.log", True),
        ("tests/test_x.py", False),
        ("pyproject.toml", False),
    ],
)
def test_gitignore_rules(rel: str, ignored: bool) -> None:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", "--no-index", rel],
        capture_output=True,
    )
    assert (result.returncode == 0) is ignored, rel
