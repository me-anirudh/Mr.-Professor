"""Phase 0 smoke test: the package skeleton installs and imports."""

import rag_papers


def test_package_imports_and_has_version() -> None:
    assert isinstance(rag_papers.__version__, str)
    assert rag_papers.__version__
