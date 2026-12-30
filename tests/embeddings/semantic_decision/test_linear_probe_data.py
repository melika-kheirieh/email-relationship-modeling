"""Guards for embedding-v3 data, confirmation seal, and experiment boundaries."""

from __future__ import annotations

from tests.helpers import ROOT
from tests.helpers.embeddings.semantic_decision import SD01, SD02, SD03, load_sd_module, skip_unless_optional_local_runs

_v3_embedding_core = load_sd_module('sd03_linear_probe', 'embedding_core')
config_hash = _v3_embedding_core.config_hash
load_confirmation_rows = _v3_embedding_core.load_confirmation_rows
load_development_rows = _v3_embedding_core.load_development_rows
load_training_cv_rows = _v3_embedding_core.load_training_cv_rows
refuse_confirmation_for_training = _v3_embedding_core.refuse_confirmation_for_training
require_confirmation_encode_authorised = _v3_embedding_core.require_confirmation_encode_authorised
require_development_fit_authorised = _v3_embedding_core.require_development_fit_authorised

_v3_policy = load_sd_module('sd03_linear_probe', 'policy')
C_GRID = _v3_policy.C_GRID
CONFIRMATION_STATUS = _v3_policy.CONFIRMATION_STATUS
DEVELOPMENT_FIT_AUTHORISED = _v3_policy.DEVELOPMENT_FIT_AUTHORISED
DEVELOPMENT_STATUS = _v3_policy.DEVELOPMENT_STATUS
INDEPENDENCE_FORBIDDEN = _v3_policy.INDEPENDENCE_FORBIDDEN
MODEL_REVISION = _v3_policy.MODEL_REVISION
PROTOCOL_STATUS = _v3_policy.PROTOCOL_STATUS
QWEN_INSTRUCTION = _v3_policy.QWEN_INSTRUCTION
TOKENIZER_REVISION = _v3_policy.TOKENIZER_REVISION
V2_MODEL_SCREEN_IS_HOLDOUT = _v3_policy.V2_MODEL_SCREEN_IS_HOLDOUT


import ast
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import pytest

EXPERIMENT = SD03
DATA_DIR = EXPERIMENT / "data"
V1_FINAL = SD01 / "data" / "final_diagnostic.jsonl"
V2_DATA = SD02 / "data"
PRODUCTION_REQUIREMENTS = ROOT / "requirements.txt"
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")

# loaded v3.embedding_core via tests.helpers.embeddings.semantic_decision
# loaded v3.policy via tests.helpers.embeddings.semantic_decision


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def development():
    return load_jsonl(DATA_DIR / "development.jsonl")


@pytest.fixture(scope="module")
def confirmation():
    return load_jsonl(DATA_DIR / "confirmation.jsonl")


@pytest.fixture(scope="module")
def freeze():
    return json.loads((EXPERIMENT / "freeze_manifest.json").read_text(encoding="utf-8"))


_COLLIDING_LOCAL_MODULES = (
    "policy",
    "embedding_core",
    "folds",
    "representation",
    "classifier",
    "validate_data",
)


@contextmanager
def _isolated_local_imports():
    saved = {
        name: sys.modules.pop(name)
        for name in _COLLIDING_LOCAL_MODULES
        if name in sys.modules
    }
    inserted = str(EXPERIMENT)
    sys.path.insert(0, inserted)
    try:
        yield
    finally:
        if inserted in sys.path:
            sys.path.remove(inserted)
        for name in _COLLIDING_LOCAL_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_v3_validator_passes():
    first = EXPERIMENT / "runs" / "confirmation" / "first"
    skip_unless_optional_local_runs(
        first / "encoded_items.jsonl",
        first / "predictions.jsonl",
    )
    with _isolated_local_imports():
        spec = importlib.util.spec_from_file_location(
            "embedding_v3_validate_data", EXPERIMENT / "validate_data.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.main() == 0



def test_development_is_sixty_six_english_roots(development):
    assert len(development) == 66
    assert {row["language"] for row in development} == {"en"}
    assert all(row.get("is_translation_of") is None for row in development)
    assert {row["data_role"] for row in development} == {"development"}
    assert all(row.get("valid_for_v3_holdout") is False for row in development)
    roles = {row["historical_v2_role"] for row in development}
    assert roles == {"prototype", "threshold_dev", "model_screen"}
    counts = defaultdict(int)
    for row in development:
        counts[row["historical_v2_role"]] += 1
    assert counts == {"prototype": 26, "threshold_dev": 19, "model_screen": 21}


def test_opened_v2_model_screen_is_development_never_holdout(development):
    assert V2_MODEL_SCREEN_IS_HOLDOUT is False
    screen = [row for row in development if row["historical_v2_role"] == "model_screen"]
    assert len(screen) == 21
    assert all(row["data_role"] == "development" for row in screen)
    assert all(row["opened_v2_model_screen_is_development"] is True for row in screen)
    assert all(row["data_role"] != "model_screen" for row in development)


def test_complete_act_states_on_development(development):
    for row in development:
        states = row["act_states"]
        assert set(states) == set(ACTS)
        for act in ACTS:
            assert states[act] in {"POSITIVE", "NEGATIVE", "AMBIGUOUS"}
            if states[act] == "AMBIGUOUS":
                assert act not in row["expected_acts"]
                assert act not in row["forbidden_acts"]


def test_no_v1_final_or_lockbox_or_public_calibration_in_v3_data(development, confirmation):
    for row in development + confirmation:
        assert not str(row["scenario_family_id"]).startswith("FD")
    assert not (DATA_DIR / "final_diagnostic.jsonl").exists()
    assert not (DATA_DIR / "public_calibration.jsonl").exists()
    assert "lockbox" not in str(DATA_DIR)


def test_confirmation_count_and_positive_support(confirmation):
    assert 21 <= len(confirmation) <= 28
    assert len(confirmation) == 25
    pos = defaultdict(int)
    for row in confirmation:
        assert row["language"] == "en"
        assert row["data_role"] == "confirmation"
        assert row["labels_authored_before_v3_fit"] is True
        assert row["independence_class"] not in INDEPENDENCE_FORBIDDEN
        for act in row["expected_acts"]:
            pos[act] += 1
    for act in ACTS:
        assert pos[act] >= 2, act
    assert pos["REQUEST"] >= 3


def test_confirmation_control_and_near_negative_coverage(confirmation):
    by_id = {row["scenario_family_id"]: row for row in confirmation}
    assert by_id["CF18_withdrawn_request_ignore_calendar"]["expected_acts"] == []
    assert by_id["CF19_sympathy_not_apology_surgery"]["expected_acts"] == []
    assert by_id["CF20_third_party_translator_criticism"]["expected_acts"] == []
    assert by_id["CF21_standing_vat_rate_not_fyi"]["expected_acts"] == []
    assert by_id["CF22_process_discussion_not_approval"]["expected_acts"] == []
    assert by_id["CF23_no_act_retainer_stands"]["control_type"] == "semantic_no_act"
    assert by_id["CF24_greeting_only_first_name"]["control_type"] == "semantic_empty_content"
    assert by_id["CF26_automated_out_of_office_ticket"]["control_gate"] == "diagnostic_only"
    assert "REQUEST" in by_id["CF25_authored_request_above_quoted_rant"]["expected_acts"]
    assert by_id["CF16_multi_apology_and_request_timesheets"]["multi_label"] is True
    assert by_id["CF17_multi_complaint_and_escalation_access"]["multi_label"] is True


def test_confirmation_not_exact_copy_of_v1_or_v2(confirmation):
    historical_texts = set()
    historical_texts.update(
        json.loads(line)["text"]
        for line in V1_FINAL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    for name in ("prototype.jsonl", "threshold_dev.jsonl", "model_screen.jsonl"):
        historical_texts.update(
            json.loads(line)["text"]
            for line in (V2_DATA / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    copied = [row["scenario_family_id"] for row in confirmation if row["text"] in historical_texts]
    assert copied == []


def test_confirmation_loader_unavailable_to_training_cv(confirmation):
    with pytest.raises(ValueError, match="unavailable to training/CV"):
        refuse_confirmation_for_training(confirmation)
    train = load_training_cv_rows()
    assert all(row["data_role"] == "development" for row in train)
    assert all(row["data_role"] != "confirmation" for row in train)
    mixed = train + confirmation[:1]
    with pytest.raises(ValueError, match="unavailable to training/CV"):
        refuse_confirmation_for_training(mixed)


def test_development_loader_does_not_load_confirmation():
    rows = load_development_rows()
    assert all(row.get("v3_split") != "confirmation" for row in rows)
    schema_only = load_confirmation_rows()
    assert schema_only
    assert all(row["data_role"] == "confirmation" for row in schema_only)


def test_confirmation_pre_fit_freeze_remains_historical(freeze):
    assert freeze["confirmation_status"] == CONFIRMATION_STATUS == "SEALED_UNOPENED"
    assert freeze["development_status"] == DEVELOPMENT_STATUS == "READY_FOR_OOF"
    assert freeze["protocol_status"] == PROTOCOL_STATUS
    assert freeze["final_confirmation_exists"] is True
    assert freeze["development_fit_authorised"] is False
    assert DEVELOPMENT_FIT_AUTHORISED is False
    assert freeze["no_qwen_confirmation_embeddings_exist"] is True
    assert freeze["config_hash"] == config_hash()
    assert freeze["model_revision"] == MODEL_REVISION
    assert freeze["tokenizer_revision"] == TOKENIZER_REVISION
    assert freeze["qwen_instruction"] == QWEN_INSTRUCTION
    assert tuple(freeze["c_grid"]) == C_GRID
    with pytest.raises(ValueError, match="not authorised yet"):
        require_development_fit_authorised()
    with pytest.raises(ValueError, match="not authorised"):
        require_confirmation_encode_authorised()


def test_encode_and_fit_runners_refuse():
    import subprocess
    import sys

    denied = subprocess.run(
        [sys.executable, str(EXPERIMENT / "run_encode.py"), "--phase", "confirmation"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode != 0
    assert "not authorised" in (denied.stderr + denied.stdout)


def test_run_encode_refuses_confirmation_and_reencode():
    import subprocess
    import sys

    denied = subprocess.run(
        [sys.executable, str(EXPERIMENT / "run_encode.py"), "--phase", "confirmation"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied.returncode != 0
    assert "not authorised" in (denied.stderr + denied.stdout)
    denied_dev = subprocess.run(
        [sys.executable, str(EXPERIMENT / "run_encode.py"), "--phase", "development"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert denied_dev.returncode != 0
    assert "historical v2 encodings" in (denied_dev.stderr + denied_dev.stdout)


def test_historical_qwen_vectors_are_development_only():
    meta = json.loads((DATA_DIR / "HISTORICAL_QWEN_DEVELOPMENT.json").read_text(encoding="utf-8"))
    assert meta["status"] == "HISTORICAL DEVELOPMENT REPRESENTATIONS"
    assert meta["not_fresh_evaluation_evidence"] is True
    vectors = load_jsonl(DATA_DIR / "historical_qwen_development_vectors.jsonl")
    development = load_jsonl(DATA_DIR / "development.jsonl")
    assert len(vectors) == len(development) == 66
    assert {item["model_revision"] for item in vectors} == {MODEL_REVISION}


def test_production_requirements_untouched():
    text = PRODUCTION_REQUIREMENTS.read_text(encoding="utf-8").strip()
    assert text == "pytest==9.1.1"
    req = (EXPERIMENT / "requirements.txt").read_text(encoding="utf-8")
    assert "scikit-learn==1.6.1" in req
    assert "torch==2.13.0" in req


def test_v3_sources_do_not_import_production_or_download_models():
    encode_only = {"embedding_backend.py", "run_confirmation.py"}
    for path in sorted(EXPERIMENT.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        if path.name not in encode_only:
            assert "from_pretrained" not in source
        tree = ast.parse(source)
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("submission"), path.name
                    assert alias.name not in {"torch", "transformers", "sklearn"}, path.name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("submission"), path.name
                assert not node.module.startswith("torch"), path.name
                assert not node.module.startswith("transformers"), path.name
                assert not node.module.startswith("sklearn"), path.name


def test_v3_does_not_import_v1_or_v2_packages():
    for path in sorted(EXPERIMENT.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("experiments.embedding.v1"), path.name
                assert not node.module.startswith("experiments.embedding.v2"), path.name
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("experiments.embedding.v1"), path.name
                    assert not alias.name.startswith("experiments.embedding.v2"), path.name
