"""Docker build-context exclusions must apply at every directory depth."""

from tests.helpers import ROOT

ANY_DEPTH = (
    "__pycache__", "*.py[cod]", ".pytest_cache", ".coverage", "htmlcov",
    ".mypy_cache", ".ruff_cache", ".DS_Store", ".vscode", ".idea",
    ".env", ".env.*", "*.key", "*.pem", "*.log", "*.tmp", "*.bak",
)


def test_dockerignore_excludes_caches_sidecars_and_secrets_recursively():
    patterns = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    # Docker matches an unprefixed pattern only at the build-context root.
    assert [p for p in ANY_DEPTH if f"**/{p}" not in patterns] == []
    assert [p for p in ANY_DEPTH if p in patterns] == []
