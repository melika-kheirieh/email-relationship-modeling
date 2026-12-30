"""Guards for embedding-v2 screening data and experiment boundaries."""

from __future__ import annotations

from tests.helpers import ROOT
from tests.helpers.embeddings.semantic_decision import SD01, SD02, load_sd_module, skip_unless_optional_local_runs

_v2_embedding_core = load_sd_module('sd02_encoder_comparison', 'embedding_core')
ALLOWED_ROLES = _v2_embedding_core.ALLOWED_ROLES
FIT_DEV_ROLES = _v2_embedding_core.FIT_DEV_ROLES
ORIGINAL_PRE_INFERENCE_CONFIG_HASH = _v2_embedding_core.ORIGINAL_PRE_INFERENCE_CONFIG_HASH
PRE_REDESIGN_ENCODE_CONFIG_HASH = _v2_embedding_core.PRE_REDESIGN_ENCODE_CONFIG_HASH
load_fit_dev_rows = _v2_embedding_core.load_fit_dev_rows
load_model_screen_rows = _v2_embedding_core.load_model_screen_rows
load_prototype_rows = _v2_embedding_core.load_prototype_rows
load_role_rows = _v2_embedding_core.load_role_rows
load_threshold_dev_rows = _v2_embedding_core.load_threshold_dev_rows
original_protocol_config_hash = _v2_embedding_core.original_protocol_config_hash
refuse_historical_encode_report = _v2_embedding_core.refuse_historical_encode_report
require_frozen_threshold_for_model_screen = _v2_embedding_core.require_frozen_threshold_for_model_screen
config_hash = _v2_embedding_core.config_hash

_v2_policy = load_sd_module('sd02_encoder_comparison', 'policy')
ADAPTIVE_QUARANTINE_FAMILIES = _v2_policy.ADAPTIVE_QUARANTINE_FAMILIES
CONTAMINATED_FORMER_PROTOTYPE_FAMILIES = _v2_policy.CONTAMINATED_FORMER_PROTOTYPE_FAMILIES
MIN_PROTOTYPE_NEGATIVE_FAMILIES = _v2_policy.MIN_PROTOTYPE_NEGATIVE_FAMILIES
MIN_PROTOTYPE_POSITIVE_FAMILIES = _v2_policy.MIN_PROTOTYPE_POSITIVE_FAMILIES


import ast
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import pytest

EXPERIMENT = SD02
DATA_DIR = EXPERIMENT / "data"
V1_FINAL = SD01 / "data" / "final_diagnostic.jsonl"
PRODUCTION_REQUIREMENTS = ROOT / "requirements.txt"
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")

# loaded v2.embedding_core via tests.helpers.embeddings.semantic_decision
# loaded v2.policy via tests.helpers.embeddings.semantic_decision


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def prototype():
    return load_jsonl(DATA_DIR / "prototype.jsonl")


@pytest.fixture(scope="module")
def threshold_dev():
    return load_jsonl(DATA_DIR / "threshold_dev.jsonl")


@pytest.fixture(scope="module")
def model_screen():
    return load_jsonl(DATA_DIR / "model_screen.jsonl")


@pytest.fixture(scope="module")
def all_rows(prototype, threshold_dev, model_screen):
    return prototype + threshold_dev + model_screen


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


def test_v2_validator_passes():
    with _isolated_local_imports():
        spec = importlib.util.spec_from_file_location(
            "embedding_v2_validate_data", EXPERIMENT / "validate_data.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        report = module.build_report()
        assert report["findings"] == []
        assert report["status"] == "PASS"


def test_no_final_diagnostic_file_in_v2_data():
    assert not (DATA_DIR / "final_diagnostic.jsonl").exists()


def test_active_development_jsonl_removed():
    assert not (DATA_DIR / "development.jsonl").exists()
    assert (DATA_DIR / "historical_pre_redesign" / "development.jsonl").is_file()
    assert (DATA_DIR / "historical_pre_redesign" / "prototype.jsonl").is_file()


def test_roles_are_the_three_redesign_roles(all_rows):
    assert {row["data_role"] for row in all_rows} == {"prototype", "threshold_dev", "model_screen"}
    assert ALLOWED_ROLES == ("prototype", "threshold_dev", "model_screen")


def test_role_loader_isolation():
    proto = load_prototype_rows()
    tdev = load_threshold_dev_rows()
    screen = load_model_screen_rows()
    assert {row["data_role"] for row in proto} == {"prototype"}
    assert {row["data_role"] for row in tdev} == {"threshold_dev"}
    assert {row["data_role"] for row in screen} == {"model_screen"}
    with pytest.raises(ValueError, match="development is not an active"):
        load_role_rows(roles=("development",))
    with pytest.raises(ValueError, match="no final confirmation"):
        load_role_rows(roles=("final_diagnostic",))


def test_no_v1_final_families(all_rows):
    leaked = [row["example_id"] for row in all_rows if str(row["scenario_family_id"]).startswith("FD")]
    assert leaked == []


def test_no_v1_final_texts_copied(all_rows):
    final_texts = {json.loads(line)["text"] for line in V1_FINAL.read_text(encoding="utf-8").splitlines() if line.strip()}
    copied = [row["example_id"] for row in all_rows if row["text"] in final_texts]
    assert copied == []


def test_families_do_not_span_roles(all_rows):
    by_family = defaultdict(set)
    for row in all_rows:
        by_family[row["scenario_family_id"]].add(row["data_role"])
    spanning = {family: sorted(roles) for family, roles in by_family.items() if len(roles) != 1}
    assert spanning == {}


def test_adaptive_families_quarantined_from_prototype_and_screen(all_rows):
    for row in all_rows:
        if row["scenario_family_id"] in ADAPTIVE_QUARANTINE_FAMILIES:
            assert row["data_role"] == "threshold_dev", row["scenario_family_id"]
            assert row.get("valid_for_model_screen") is False
            assert row.get("independent_evidence") is False
    for family in CONTAMINATED_FORMER_PROTOTYPE_FAMILIES:
        roles = {row["data_role"] for row in all_rows if row["scenario_family_id"] == family}
        assert roles == {"threshold_dev"}
        assert any(row.get("pre_redesign_role") == "prototype" for row in all_rows if row["scenario_family_id"] == family)


def test_prototype_minimum_support_or_explicit_inconclusive(prototype):
    support = {act: {"positive": set(), "negative": set()} for act in ACTS}
    for row in prototype:
        for act in row["expected_acts"]:
            support[act]["positive"].add(row["scenario_family_id"])
        for act in row["forbidden_acts"]:
            support[act]["negative"].add(row["scenario_family_id"])
    for act in ACTS:
        n_pos = len(support[act]["positive"])
        n_neg = len(support[act]["negative"])
        assert n_pos >= MIN_PROTOTYPE_POSITIVE_FAMILIES, act
        assert n_neg >= MIN_PROTOTYPE_NEGATIVE_FAMILIES, act


def test_translations_are_not_independent_families(all_rows):
    by_family = defaultdict(list)
    for row in all_rows:
        by_family[row["scenario_family_id"]].append(row)
    for family, members in by_family.items():
        roots = [row for row in members if row["is_translation_of"] is None]
        assert len(roots) == 1, family
        assert roots[0]["language"] == "en", family
        for row in members:
            if row["is_translation_of"]:
                assert row["is_translation_of"] == roots[0]["example_id"]


def test_model_screen_has_complete_act_state(model_screen):
    for row in model_screen:
        expected = set(row["expected_acts"])
        forbidden = set(row["forbidden_acts"])
        ambiguous = set(row.get("ambiguous_acts") or [])
        assert expected | forbidden | ambiguous == set(ACTS), row["example_id"]
        assert not (expected & forbidden)
        assert not (expected & ambiguous)
        assert not (forbidden & ambiguous)


def test_gold_labels_exist_before_predictions(all_rows):
    for row in all_rows:
        assert "expected_acts" in row
        assert "forbidden_acts" in row
        assert row["label_rationale"]
        assert "predicted_acts" not in row
        assert row.get("labels_authored_before_post_redesign_inference") is True


def test_no_v2_final_file_exists():
    assert not (DATA_DIR / "final.jsonl").exists()
    assert not (DATA_DIR / "final_diagnostic.jsonl").exists()
    registry = json.loads((DATA_DIR / "scenario_families.json").read_text(encoding="utf-8"))
    assert registry["no_v2_final_confirmation_set"] is True
    assert registry["final_confirmation_exists"] is False


def test_production_requirements_have_no_embedding_deps():
    text = PRODUCTION_REQUIREMENTS.read_text(encoding="utf-8").strip()
    assert text == "pytest==9.1.1"
    v2_req = (EXPERIMENT / "requirements.txt").read_text(encoding="utf-8")
    assert "transformers==" in v2_req
    assert "torch==" in v2_req


def _python_sources() -> list[Path]:
    return sorted(path for path in EXPERIMENT.glob("*.py"))


def test_v2_sources_do_not_open_v1_final_or_lockbox_for_modelling():
    forbidden_substrings = (
        "test_adversarial_lockbox",
        "fixtures/adversarial/lockbox",
    )
    encode_forbidden = (
        "final_diagnostic.jsonl",
    )
    for path in _python_sources():
        source = path.read_text(encoding="utf-8")
        if path.name not in {"validate_data.py", "embedding_core.py"}:
            for marker in forbidden_substrings:
                assert marker not in source, f"{path.name} mentions lockbox"
        if path.name in {
            "run_encode.py",
            "run_representation_screen.py",
            "run_classifier_screen.py",
            "embedding_backend.py",
            "classifier.py",
            "representation.py",
            "policy.py",
        }:
            for marker in encode_forbidden:
                assert marker not in source, f"{path.name} must not reference v1 final"


def test_v2_sources_do_not_import_production_pipeline():
    for path in _python_sources():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("submission"), path.name
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("submission"), path.name


def test_threshold_selection_code_cannot_load_model_screen():
    source = (EXPERIMENT / "run_classifier_screen.py").read_text(encoding="utf-8")
    assert "load_threshold_dev_rows" in source
    assert "load_model_screen_rows" in source
    assert '--stage", required=True' in source or '"--stage"' in source
    classifier = (EXPERIMENT / "classifier.py").read_text(encoding="utf-8")
    assert "refuse_wrong_role_for_threshold" in classifier
    assert "refuse_wrong_role_for_model_selection" in classifier
    with pytest.raises(ValueError, match="threshold selection must not use model_screen"):
        refuse_wrong_role_for_threshold = load_sd_module('sd02_encoder_comparison', 'classifier').refuse_wrong_role_for_threshold

        refuse_wrong_role_for_threshold([{"data_role": "model_screen"}])
    with pytest.raises(ValueError, match="model selection must not use threshold_dev"):
        refuse_wrong_role_for_model_selection = load_sd_module('sd02_encoder_comparison', 'classifier').refuse_wrong_role_for_model_selection

        refuse_wrong_role_for_model_selection([{"data_role": "threshold_dev"}])


def test_pre_redesign_archive_and_encodes_are_preserved():
    pre = json.loads((EXPERIMENT / "PRE_REDESIGN_ENCODES.json").read_text(encoding="utf-8"))
    assert pre["invalid_for_post_redesign_comparison"] is True
    assert pre["status"] == "PRE_REDESIGN"
    assert (DATA_DIR / "historical_pre_redesign" / "prototype.jsonl").is_file()
    freeze = json.loads((EXPERIMENT / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert freeze["protocol_status"] == "FROZEN_FOR_SCREENING"
    assert freeze["protocol_revision"] == "POST_FINAL_PRE_INFERENCE_AUDIT"
    assert freeze["final_confirmation_exists"] is False
    assert freeze["model_screen_status"] == "SEALED_UNOPENED"
    assert freeze["config_hash"] != pre["config_hash"]
    assert freeze["pre_redesign_config_hash_satisfies_this_freeze"] is False
    superseded = json.loads((EXPERIMENT / "freeze_manifest.pre_final_audit.json").read_text(encoding="utf-8"))
    assert superseded["protocol_status"] == "SUPERSEDED_BEFORE_INFERENCE"
    assert superseded["historical_config_hash"] == freeze["supersedes"]
    assert freeze["config_hash"] != superseded["historical_config_hash"]
    assert freeze["historical_pre_redesign_encodes_cannot_satisfy_this_freeze"] is True
    assert freeze["no_threshold_selected_yet"] is True
    assert freeze["language_consistency_is_promising_gate"] is False
    assert freeze["approval_model_screen_evidence"] == "INCONCLUSIVE"
    assert config_hash() != freeze["config_hash"]

    phase_b = json.loads((EXPERIMENT / "freeze_manifest.phase_b.json").read_text(encoding="utf-8"))
    assert phase_b["original_protocol_config_hash"] == freeze["config_hash"]
    assert phase_b["original_historical_freeze_unchanged"] is True
    assert phase_b["model_screen_status"] == "SEALED_UNOPENED"
    assert phase_b["thresholds_frozen"] is True
    assert phase_b["phase_c_not_started"] is True
    assert phase_b["cosine_amendment"]["classification"] == "RUNTIME NUMERICAL CORRECTNESS FIX"
    assert set(phase_b["phase_b_eligibility_summary"]) == {"e5_small", "e5_base", "qwen3_06b"}
    original_phase_b_sha = hashlib.sha256(
        (EXPERIMENT / "freeze_manifest.phase_b.json").read_bytes()
    ).hexdigest()
    assert original_phase_b_sha == "e897f8666de8720c1d8aecb6c5be63b087c7dd44ca9fc8d9ddd377b0f1dbd7f5"
    superseded = EXPERIMENT / "freeze_manifest.phase_b.superseded_before_model_screen.json"
    assert hashlib.sha256(superseded.read_bytes()).hexdigest() == original_phase_b_sha
    for key in ("e5_small", "e5_base", "qwen3_06b"):
        assert phase_b["candidates"][key]["selected_numeric_threshold"] == 0.4


def test_threshold_policy_amendment_preserves_original_phase_b_and_keeps_screen_sealed():
    THRESHOLD_GRID = load_sd_module('sd02_encoder_comparison', 'policy').THRESHOLD_GRID

    original_phase_b_sha = hashlib.sha256(
        (EXPERIMENT / "freeze_manifest.phase_b.json").read_bytes()
    ).hexdigest()
    assert original_phase_b_sha == "e897f8666de8720c1d8aecb6c5be63b087c7dd44ca9fc8d9ddd377b0f1dbd7f5"
    amendment = json.loads((EXPERIMENT / "THRESHOLD_POLICY_AMENDMENT.json").read_text(encoding="utf-8"))
    assert amendment["MODEL_SCREEN_WAS_SEALED_DURING_AMENDMENT"] is True
    assert amendment["previous_phase_b_seal_sha256"] == original_phase_b_sha
    assert amendment["protocol_freeze"] == ORIGINAL_PRE_INFERENCE_CONFIG_HASH
    assert amendment["old_thresholds"] == {"e5_small": 0.4, "e5_base": 0.4, "qwen3_06b": 0.4}
    assert amendment["threshold_grid"] == list(THRESHOLD_GRID)
    assert THRESHOLD_GRID == (
        -0.20, -0.10, -0.05, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.40
    )
    amended = json.loads((EXPERIMENT / "freeze_manifest.phase_b.amended.json").read_text(encoding="utf-8"))
    assert amended["original_phase_b_seal_sha256"] == original_phase_b_sha
    assert amended["original_phase_b_status"] == "SUPERSEDED_BEFORE_MODEL_SCREEN"
    assert amended["threshold_policy_amended_before_screen"] is True
    assert amended["model_screen_status"] == "SEALED_UNOPENED"
    assert amended["model_screen_encoded"] is False
    assert amended["model_screen_scored"] is False
    assert amended["thresholds_frozen"] is True
    assert amended["phase_c_not_started"] is True
    assert amended["threshold_grid"] == list(THRESHOLD_GRID)
    clf_root = EXPERIMENT / "runs" / "post_redesign" / "fit_dev" / "classifier"
    skip_unless_optional_local_runs(clf_root)
    for key in ("e5_small", "e5_base", "qwen3_06b"):
        old_thr = json.loads((clf_root / key / "superseded_never_fire_0.40" / "threshold.json").read_text())
        new_thr = json.loads((clf_root / key / "threshold.json").read_text())
        assert old_thr["selected_numeric_threshold"] == 0.4
        assert new_thr["status"] in {"THRESHOLD_FROZEN", "THRESHOLD_INCONCLUSIVE"}
        assert new_thr["selection_mode"] != "THRESHOLD_INCONCLUSIVE" or new_thr["selected_numeric_threshold"] is None
        if new_thr["status"] == "THRESHOLD_FROZEN":
            assert new_thr["selected_numeric_threshold"] != 0.4
            assert new_thr["selected_numeric_threshold"] in THRESHOLD_GRID
        grid = json.loads((clf_root / key / "threshold_grid.json").read_text())
        archived = json.loads((clf_root / key / "superseded_never_fire_0.40" / "threshold_grid.json").read_text())
        assert [row["threshold"] for row in grid["grid"]] == list(THRESHOLD_GRID)
        assert [row["threshold"] for row in archived["grid"]] == list(THRESHOLD_GRID)
        assert amended["candidates"][key]["phase_b_eligibility"] in {
            "READY_FOR_MODEL_SCREEN",
            "DO_NOT_OPEN_SCREEN",
        }
    # Historical amended Phase B seal remains sealed. Live Phase C artefacts
    # are recorded separately and must not rewrite this file.
    assert amended["phase_c_not_started"] is True
    assert hashlib.sha256((EXPERIMENT / "freeze_manifest.phase_b.amended.json").read_bytes()).hexdigest() == (
        "ec83e54ee48754aad402d496e774807c9893fb5487a04c8f34b703688870727b"
    )


def test_phase_a_fit_dev_cannot_load_model_screen():
    assert FIT_DEV_ROLES == ("prototype", "threshold_dev")
    rows = load_fit_dev_rows()
    assert {row["data_role"] for row in rows} == {"prototype", "threshold_dev"}
    assert all(row["data_role"] != "model_screen" for row in rows)
    encode_src = (EXPERIMENT / "run_encode.py").read_text(encoding="utf-8")
    assert "load_fit_dev_rows" in encode_src
    assert "PHASE_FIT_DEV" in encode_src
    assert "require_frozen_threshold_for_model_screen" in encode_src


def test_model_screen_runner_requires_frozen_per_model_threshold(tmp_path):
    with pytest.raises(ValueError, match="frozen per-model threshold"):
        require_frozen_threshold_for_model_screen("e5_small", tmp_path / "missing.json")
    screen_src = (EXPERIMENT / "run_classifier_screen.py").read_text(encoding="utf-8")
    assert "require_frozen_threshold_for_model_screen" in screen_src
    assert "FIT_DEV_CLASSIFIER_ROOT" in screen_src or "threshold.json" in screen_src


def test_historical_encode_report_cannot_satisfy_current_freeze():
    with pytest.raises(ValueError, match="pre-redesign encode cannot satisfy"):
        refuse_historical_encode_report({"config_hash": PRE_REDESIGN_ENCODE_CONFIG_HASH})
    freeze = json.loads((EXPERIMENT / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert freeze["config_hash"] == ORIGINAL_PRE_INFERENCE_CONFIG_HASH
    assert original_protocol_config_hash() == ORIGINAL_PRE_INFERENCE_CONFIG_HASH
    refuse_historical_encode_report({"config_hash": ORIGINAL_PRE_INFERENCE_CONFIG_HASH})
    with pytest.raises(ValueError, match="original protocol freeze"):
        refuse_historical_encode_report({"config_hash": "0" * 64})


def test_final_audit_recodes_are_ambiguous_not_positive(prototype, model_screen):
    mapping = {
        "V2P10_complaint_neg_neutral_registry_backlog": "FYI",
        "V2P11_escalation_partners_meeting_agenda": "COMPLAINT",
        "PF07_apology_fault": "FYI",
        "V2P07_apology_ownership_missed_exhibit": "FYI",
        "PF12_complaint_near_negative_third_party": "FYI",
    }
    by_family = defaultdict(list)
    for row in prototype:
        by_family[row["scenario_family_id"]].append(row)
    for family, act in mapping.items():
        for row in by_family[family]:
            assert row["act_states"][act] == "AMBIGUOUS"
            assert act in row["ambiguous_acts"]
            assert act not in row["forbidden_acts"]
            assert act not in row["expected_acts"]
    for row in model_screen:
        if row["scenario_family_id"] == "MS18_withdrawn_occupancy_schedule":
            assert row["act_states"]["FYI"] == "AMBIGUOUS"
            assert "FYI" in row["ambiguous_acts"]
            assert row["act_states"]["REQUEST"] == "NEGATIVE"
            assert "REQUEST" in row["forbidden_acts"]


def test_approval_model_screen_support_is_single_family(model_screen):
    roots = [row for row in model_screen if row.get("is_translation_of") is None]
    approval = [
        row["scenario_family_id"]
        for row in roots
        if "APPROVAL" in row["expected_acts"]
    ]
    assert approval == ["MS03_approval_release_retention"]


def test_ms14_ms15_hard_controls_and_ms16_diagnostic(model_screen):
    by_family = {}
    for row in model_screen:
        if row.get("is_translation_of") is None:
            by_family[row["scenario_family_id"]] = row
    assert by_family["MS14_no_act_index_plan"]["control_gate"] == "hard_empty_prediction"
    assert by_family["MS14_no_act_index_plan"]["control_type"] == "semantic_no_act"
    assert by_family["MS15_insufficiency_greeting"]["control_gate"] == "hard_empty_prediction"
    assert by_family["MS15_insufficiency_greeting"]["control_type"] == "semantic_empty_content"
    assert by_family["MS15_insufficiency_greeting"].get("not_production_wordcount_guard") is True
    assert by_family["MS16_automated_ticket_receipt"]["control_gate"] == "diagnostic_only"
    assert by_family["MS17_authored_vs_forwarded_outburst"].get("control_gate") != "hard_empty_prediction"
    assert "REQUEST" in by_family["MS17_authored_vs_forwarded_outburst"]["expected_acts"]


def test_phase_c_first_screen_all_drop_without_retuning():
    phase_c = json.loads((EXPERIMENT / "freeze_manifest.phase_c.json").read_text(encoding="utf-8"))
    amended = json.loads((EXPERIMENT / "freeze_manifest.phase_b.amended.json").read_text(encoding="utf-8"))
    freeze = json.loads((EXPERIMENT / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert freeze["model_screen_status"] == "SEALED_UNOPENED"
    assert phase_c["model_screen_status"] == "OPENED_AND_SCORED_ONCE"
    assert phase_c["first_screen_access"] is True
    assert phase_c["first_screen_access_reproduction"] is False
    assert phase_c["final_confirmation_exists"] is False
    assert phase_c["thresholds_changed_after_screen"] is False
    assert phase_c["no_retuning"] is True
    assert phase_c["thresholds"] == {"e5_small": 0.02, "e5_base": 0.02, "qwen3_06b": 0.06}
    assert phase_c["amended_phase_b_seal_sha256"] == (
        "ec83e54ee48754aad402d496e774807c9893fb5487a04c8f34b703688870727b"
    )
    assert phase_c["model_screen_data_hash"] == (
        "02eaa285d93d84afae57e8a3a0d94c9658ded759320fe6b330d05f1cd3bd0424"
    )
    assert phase_c["candidate_status"] == {
        "e5_small": "DROP",
        "e5_base": "DROP",
        "qwen3_06b": "DROP",
    }
    assert phase_c["any_promising"] is False
    assert phase_c["justifies_embedding_semantic_integration"] == "NO"
    assert phase_c["implementation_hashes"]["policy_matches_amended_phase_b"] is True
    assert phase_c["implementation_hashes"]["classifier_matches_amended_phase_b"] is True
    assert phase_c["implementation_hashes"]["representation_matches_amended_phase_b"] is True
    clf_root = EXPERIMENT / "runs" / "post_redesign" / "fit_dev" / "classifier"
    skip_unless_optional_local_runs(clf_root)
    for key, threshold in phase_c["thresholds"].items():
        live = json.loads((clf_root / key / "threshold.json").read_text(encoding="utf-8"))
        assert live["threshold"] == threshold
        assert live["forced_threshold"] is False
        assert (
            hashlib.sha256((clf_root / key / "threshold.json").read_bytes()).hexdigest()
            == amended["candidates"][key]["threshold_artifact_sha256"]
        )
        screen_report = json.loads(
            (
                EXPERIMENT
                / "runs"
                / "post_redesign"
                / "model_screen"
                / "classifier"
                / key
                / "classifier_report.json"
            ).read_text(encoding="utf-8")
        )
        assert screen_report["applied_threshold"] == threshold
        assert screen_report["forced_threshold"] is False
        assert screen_report["status"] == "DROP"
        assert screen_report["first_screen_access"] is True
