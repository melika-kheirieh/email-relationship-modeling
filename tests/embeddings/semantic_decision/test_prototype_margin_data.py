"""Guards for the embedding-v1 experiment data roles (Block A2).

These tests validate experiment manifests only. They import no production module,
run no model and touch no official input or reference data. The leakage invariants
are re-checked here independently of the experiment validator, so a bug in the
validator cannot silently pass the data roles.
"""

import hashlib
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import pytest

from tests.helpers.embeddings.semantic_decision import ROOT, SD01

EXPERIMENT_DIR = SD01
DATA_DIR = EXPERIMENT_DIR / "data"
SEAL_FILE = DATA_DIR / "FINAL_DIAGNOSTIC_SHA256.txt"

ROLE_FILES = {
    "prototype": "prototype.jsonl",
    "development": "development.jsonl",
    "final_diagnostic": "final_diagnostic.jsonl",
}

ACTS = frozenset(
    {"REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL"}
)
LANGUAGES = frozenset({"en", "fr", "nl"})


def load_role(role):
    path = DATA_DIR / ROLE_FILES[role]
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.fixture(scope="module")
def rows_by_role():
    return {role: load_role(role) for role in ROLE_FILES}


@pytest.fixture(scope="module")
def all_rows(rows_by_role):
    return [row for rows in rows_by_role.values() for row in rows]


@pytest.fixture(scope="module")
def registry():
    return json.loads((DATA_DIR / "scenario_families.json").read_text(encoding="utf-8"))


def test_experiment_validator_reports_no_findings():
    spec = importlib.util.spec_from_file_location(
        "embedding_v1_validate_data", EXPERIMENT_DIR / "validate_data.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    report = module.build_report()
    assert report["findings"] == []
    assert report["status"] == "PASS"


def test_example_ids_are_unique_across_every_role(all_rows):
    ids = [row["example_id"] for row in all_rows]
    duplicates = sorted({name for name in ids if ids.count(name) > 1})
    assert duplicates == []


def test_no_example_appears_in_more_than_one_role(rows_by_role):
    seen = defaultdict(set)
    for role, rows in rows_by_role.items():
        for row in rows:
            seen[row["example_id"]].add(role)
    assert {name: sorted(roles) for name, roles in seen.items() if len(roles) > 1} == {}


def test_no_scenario_family_crosses_data_roles(all_rows):
    roles_by_family = defaultdict(set)
    for row in all_rows:
        roles_by_family[row["scenario_family_id"]].add(row["data_role"])
    crossing = {
        family: sorted(roles)
        for family, roles in roles_by_family.items()
        if len(roles) > 1
    }
    assert crossing == {}


def test_final_diagnostic_shares_no_family_with_prototype_or_development(rows_by_role):
    fit_and_dev = {
        row["scenario_family_id"]
        for role in ("prototype", "development")
        for row in rows_by_role[role]
    }
    final = {row["scenario_family_id"] for row in rows_by_role["final_diagnostic"]}
    assert sorted(fit_and_dev & final) == []


def test_no_text_is_reused_across_roles(all_rows):
    roles_by_text = defaultdict(set)
    for row in all_rows:
        roles_by_text[" ".join(row["text"].lower().split())].add(row["data_role"])
    shared = [text for text, roles in roles_by_text.items() if len(roles) > 1]
    assert shared == []


def test_translation_members_stay_inside_their_own_family(all_rows):
    by_id = {row["example_id"]: row for row in all_rows}
    for row in all_rows:
        parent_id = row["is_translation_of"]
        if parent_id is None:
            continue
        assert parent_id in by_id, row["example_id"]
        assert by_id[parent_id]["scenario_family_id"] == row["scenario_family_id"]


def test_act_labels_and_languages_are_valid(all_rows):
    for row in all_rows:
        assert row["language"] in LANGUAGES, row["example_id"]
        assert set(row["expected_acts"]) <= ACTS, row["example_id"]
        assert set(row["forbidden_acts"]) <= ACTS, row["example_id"]


def test_expected_and_forbidden_acts_never_overlap(all_rows):
    for row in all_rows:
        overlap = set(row["expected_acts"]) & set(row["forbidden_acts"])
        assert overlap == set(), row["example_id"]


def test_abstention_rows_carry_no_expected_acts(all_rows):
    for row in all_rows:
        if row["expected_verdict"] == "INSUFFICIENT_EVIDENCE":
            assert row["expected_acts"] == [], row["example_id"]


def test_every_final_example_has_written_expectations_and_a_rationale(rows_by_role):
    for row in rows_by_role["final_diagnostic"]:
        assert row["expected_verdict"] in {"SCORED", "INSUFFICIENT_EVIDENCE"}
        assert isinstance(row["expected_acts"], list)
        assert row["label_rationale"].strip(), row["example_id"]
        assert row["provenance"]["rubric_ref"], row["example_id"]


def test_tone_is_deliberately_unlabelled_because_it_is_a_control(all_rows):
    for row in all_rows:
        assert row["expected_tone"] is None, row["example_id"]


def test_all_seven_acts_appear_in_the_experiment_data(all_rows):
    present = {act for row in all_rows for act in row["expected_acts"]}
    assert sorted(ACTS - present) == []


def test_all_seven_acts_appear_in_the_final_diagnostic(rows_by_role):
    present = {
        act for row in rows_by_role["final_diagnostic"] for act in row["expected_acts"]
    }
    assert sorted(ACTS - present) == []


def test_every_family_is_registered_with_a_matching_role(all_rows, registry):
    registered = {entry["family_id"]: entry["role"] for entry in registry["new_families"]}
    for row in all_rows:
        family = row["scenario_family_id"]
        assert family in registered, family
        assert registered[family] == row["data_role"], family


def test_recall_gap_acts_have_at_least_two_independent_final_families(rows_by_role):
    """A1 found all act precision at 1.0, so only these acts are the recall target."""
    families_per_act = defaultdict(set)
    for row in rows_by_role["final_diagnostic"]:
        for act in row["expected_acts"]:
            families_per_act[act].add(row["scenario_family_id"])
    for act in ("FYI", "APOLOGY", "COMPLAINT", "ESCALATION", "REQUEST"):
        assert len(families_per_act[act]) >= 2, act


def test_final_diagnostic_matches_its_recorded_freeze_hash():
    digest = hashlib.sha256(
        (DATA_DIR / ROLE_FILES["final_diagnostic"]).read_bytes()
    ).hexdigest()
    sealed = {}
    for line in SEAL_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            recorded, _, name = line.partition("  ")
            sealed[name.strip()] = recorded.strip()
    assert sealed["experiments/embeddings/semantic_decision/01_prototype_margin/data/final_diagnostic.jsonl"] == digest


def test_no_embedding_dependency_leaked_into_the_production_requirements():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    for package in (
        "torch",
        "transformers",
        "sentence-transformers",
        "sentence_transformers",
        "onnxruntime",
        "numpy",
        "scikit-learn",
        "faiss",
    ):
        assert package not in requirements, package
