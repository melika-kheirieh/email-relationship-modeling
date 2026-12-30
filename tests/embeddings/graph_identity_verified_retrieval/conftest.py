"""Activate Graph Identity Hybrid src for this test directory only."""

from __future__ import annotations

import pytest

from tests.helpers.embeddings.graph_identity_hybrid import activate_src

_GIH_TESTS = "/tests/embeddings/graph_identity_verified_retrieval/"


def _is_gih_test(path: object) -> bool:
    return _GIH_TESTS in str(path).replace("\\", "/")


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    del parent
    if _is_gih_test(module_path):
        activate_src()
    yield


activate_src()
