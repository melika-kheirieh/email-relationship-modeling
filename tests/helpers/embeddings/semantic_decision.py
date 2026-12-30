"""Test-side path resolution for migrated semantic-decision experiments.

Historical trees now live under numbered directories that are not valid Python
identifiers (`01_prototype_margin`, …). Tests load those modules through this
helper instead of editing sealed historical source or using repo-root sys.path
hacks.

Each experiment is exposed as a virtual package (`sd01_prototype_margin`, …)
so sibling relative imports (`from .policy import …`) keep working and v2/v3
generic names such as `policy` do not collide.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from tests.helpers import ROOT
SD = ROOT / "experiments" / "embeddings" / "semantic_decision"
SD01 = SD / "01_prototype_margin"
SD02 = SD / "02_encoder_comparison"
SD03 = SD / "03_linear_probe"
DOCS = ROOT / "docs" / "embeddings"
DOCS_SD = DOCS / "semantic_decision"
UMBRELLA_FINAL_JSON = ROOT / "experiments" / "embeddings" / "FINAL.json"
SD_FINAL_JSON = SD / "FINAL.json"
UMBRELLA_FINAL_MD = DOCS / "FINAL.md"
SD_FINAL_MD = DOCS_SD / "FINAL.md"
PORTABILITY_MD = DOCS / "PORTABILITY.md"

PACKAGES = {
    "sd01_prototype_margin": SD01,
    "sd02_encoder_comparison": SD02,
    "sd03_linear_probe": SD03,
}

HISTORICAL_SD_FINAL_SHA256 = (
    "1109f3009e6da1f545502c1df5df74a4af536818afd43716dfa0eaba3f3f678d"
)

OPTIONAL_LOCAL_RUNS_SKIP_REASON = (
    "optional historical local run artifacts are not part of a clean checkout"
)


def skip_unless_optional_local_runs(*paths: Path) -> None:
    """Skip remaining run-history checks when gitignored local ``runs/`` are absent.

    Callers must already have asserted canonical tracked/sealed artefacts.
    Local ``runs/`` trees are intentionally not committed.
    """
    import pytest

    if any(not path.exists() for path in paths):
        pytest.skip(OPTIONAL_LOCAL_RUNS_SKIP_REASON)


def _ensure_package(name: str, directory: Path) -> None:
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__path__", None) == [str(directory)]:
        return
    pkg = types.ModuleType(name)
    pkg.__path__ = [str(directory)]
    pkg.__package__ = name
    pkg.__file__ = str(directory / "__init__.py")
    sys.modules[name] = pkg


def load_sd_module(package: str, module: str):
    """Load `module.py` from a semantic-decision experiment as `package.module`."""
    directory = PACKAGES[package]
    _ensure_package(package, directory)
    qualname = f"{package}.{module}"
    cached = sys.modules.get(qualname)
    if cached is not None:
        return cached
    path = directory / f"{module}.py"
    spec = importlib.util.spec_from_file_location(
        qualname,
        path,
        submodule_search_locations=[str(directory)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = package
    sys.modules[qualname] = mod
    spec.loader.exec_module(mod)
    return mod
