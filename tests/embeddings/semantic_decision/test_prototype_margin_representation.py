from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import load_sd_module, SD01

_v1_embedding_core = load_sd_module('sd01_prototype_margin', 'embedding_core')
DATA_DIR = _v1_embedding_core.DATA_DIR
EmbeddingConfig = _v1_embedding_core.EmbeddingConfig
LocalEmbeddingCache = _v1_embedding_core.LocalEmbeddingCache
build_cache_key = _v1_embedding_core.build_cache_key
load_role_rows = _v1_embedding_core.load_role_rows
prefix_once = _v1_embedding_core.prefix_once
select_rows_for_embedding = _v1_embedding_core.select_rows_for_embedding

_v1_embedding_backend = load_sd_module('sd01_prototype_margin', 'embedding_backend')
TokenizedItem = _v1_embedding_backend.TokenizedItem

_v1_run_embedding_smoke = load_sd_module('sd01_prototype_margin', 'run_embedding_smoke')
encode_rows = _v1_run_embedding_smoke.encode_rows


import json
from pathlib import Path

import pytest

# loaded v1.embedding_backend via tests.helpers.embeddings.semantic_decision
# loaded v1.embedding_core via tests.helpers.embeddings.semantic_decision
# loaded v1.run_embedding_smoke via tests.helpers.embeddings.semantic_decision


class FakeBackend:
    model_dimensionality = 384

    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self.encode_calls = 0
        self.tokenize_calls = 0

    def tokenized_item(self, example_id: str, text: str) -> TokenizedItem:
        self.tokenize_calls += 1
        prefixed = prefix_once(text, self.config.prefix)
        token_count = len(prefixed.split())
        return TokenizedItem(
            example_id=example_id,
            text=text,
            prefixed_text=prefixed,
            token_count=token_count,
            supported=True,
        )

    def encode_supported_batch(self, items):
        self.encode_calls += 1
        return [[0.0, 1.0, 0.0, 0.0] + [0.0] * 380 for _ in items]


def test_prefix_is_added_exactly_once():
    assert prefix_once("hello", "query: ") == "query: hello"
    with pytest.raises(ValueError):
        prefix_once("query: hello", "query: ")


def test_same_config_and_text_reuse_the_same_cache_key():
    config = EmbeddingConfig()
    prefixed = prefix_once("hello world", config.prefix)
    text_sha_1, key_1 = build_cache_key(config, prefixed)
    text_sha_2, key_2 = build_cache_key(config, prefixed)
    assert text_sha_1 == text_sha_2
    assert key_1 == key_2


def test_select_rows_excludes_final_diagnostic():
    rows = load_role_rows()
    selected = select_rows_for_embedding(rows)
    assert all(row["data_role"] in {"prototype", "development"} for row in selected)
    assert all(not row["scenario_family_id"].startswith("FD") for row in selected)


def test_full_manifest_has_no_final_diagnostic_rows():
    rows = load_role_rows()
    assert not any(row["data_role"] == "final_diagnostic" for row in rows)


def test_encode_rows_populates_cache_and_provenance(tmp_path):
    config = EmbeddingConfig()
    backend = FakeBackend(config)
    cache = LocalEmbeddingCache(tmp_path)
    rows = load_role_rows()[:2]

    encoded_1, report_1 = encode_rows(backend, config, rows, cache=cache, use_cache=True)
    encoded_2, report_2 = encode_rows(backend, config, rows, cache=cache, use_cache=True)

    assert report_1["supported"] == 2
    assert report_1["cache_misses"] == 2
    assert report_2["cache_hits"] == 2
    assert backend.encode_calls == 2
    assert backend.tokenize_calls == 2
    assert len(encoded_1) == len(encoded_2) == 2
    assert encoded_1[0]["provenance"]["embedding_dimensionality"] == 384
    assert encoded_1[0]["provenance"]["prefix"] == "query: "
    assert encoded_1[0]["supported"] is True
    assert encoded_1[0]["vector"] == encoded_2[0]["vector"]


def test_cache_files_remain_local_and_untracked(tmp_path):
    cache = LocalEmbeddingCache(tmp_path)
    config = EmbeddingConfig()
    prefixed = prefix_once("hello world", config.prefix)
    _, key = build_cache_key(config, prefixed)
    payload = {"cache_key": key, "encoded_item": {"vector": [1.0, 0.0], "supported": True}}
    path = cache.store(key, payload)
    assert path.parent == tmp_path
    assert path.is_file()
    assert json.loads(path.read_text())["cache_key"] == key
    assert str(DATA_DIR) not in str(path)
