"""Final v3 confirmation-candidate freeze. Heads remain frozen after confirmation."""

from __future__ import annotations

from tests.helpers.embeddings.semantic_decision import SD03


import json
from pathlib import Path

EXPERIMENT = SD03
DATA = EXPERIMENT / "data"
FINAL = EXPERIMENT / "final_candidate"
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
FROZEN_C = 1.0
FROZEN_THRESHOLDS = {
    "REQUEST": 0.55,
    "APPROVAL": 0.5,
    "FYI": 0.5,
    "APOLOGY": 0.5,
    "COMPLAINT": 0.55,
    "ESCALATION": 0.5,
    "SOCIAL": 0.5,
}
DEVELOPMENT_FIT_SEAL_SHA = "c2252fcf4583929bfb826466f6efce22a34d01d3386623a571998e3d9f0ba0db"
FINAL_CANDIDATE_SEAL_SHA = "9bd9a63fb378a2cb3c5298c56ab238187d9a6f5f6e924abb10a6adf9394da3cd"
PRE_FIT_CONFIG_HASH = "91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c"
CONFIRMATION_SHA = "f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457"


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exactly_seven_heads_at_frozen_c():
    catalog = _load(FINAL / "heads.json")
    seal = _load(EXPERIMENT / "freeze_manifest.final_candidate.json")
    assert catalog["n_heads"] == 7
    assert list(catalog["acts"]) == list(ACTS)
    assert catalog["C"] == FROZEN_C == seal["selected_C"]
    assert set(catalog["heads"]) == set(ACTS)
    for act in ACTS:
        spec = _load(FINAL / "heads" / f"{act}.json")
        assert spec["C"] == FROZEN_C
        assert spec["logistic"]["C"] == FROZEN_C
        assert spec["logistic"]["penalty"] == "l2"
        assert spec["logistic"]["solver"] == "lbfgs"
        assert spec["coefficient_dimension"] == 1024
        assert len(spec["coef"]) == 1024
        assert (FINAL / "heads" / f"{act}.npz").is_file()
        assert (FINAL / "sklearn" / f"{act}.pkl").is_file()


def test_thresholds_match_development_fit_seal():
    seal = _load(EXPERIMENT / "freeze_manifest.final_candidate.json")
    devfit = _load(EXPERIMENT / "freeze_manifest.development_fit.json")
    thresholds = _load(EXPERIMENT / "thresholds.json")
    selected = _load(EXPERIMENT / "selected_C.json")
    ready = _load(EXPERIMENT / "ready_for_confirmation.json")
    assert _sha(EXPERIMENT / "freeze_manifest.development_fit.json") == DEVELOPMENT_FIT_SEAL_SHA
    assert selected["selected_C"] == FROZEN_C
    assert thresholds["C"] == FROZEN_C
    assert ready["status"] == "READY_FOR_CONFIRMATION"
    assert seal["thresholds"] == FROZEN_THRESHOLDS
    for act in ACTS:
        assert thresholds["acts"][act]["threshold"] == FROZEN_THRESHOLDS[act]
        assert devfit["thresholds"][act]["threshold"] == FROZEN_THRESHOLDS[act]
        assert seal["heads"][act]["threshold"] == FROZEN_THRESHOLDS[act]


def test_ambiguous_excluded_and_all_eligible_development_rows_used():
    development = _jsonl(DATA / "development.jsonl")
    assert len(development) == 66
    by_id = {row["example_id"]: row for row in development}
    for act in ACTS:
        spec = _load(FINAL / "heads" / f"{act}.json")
        included = spec["included_example_ids"]
        excluded = spec["excluded_ambiguous_example_ids"]
        assert spec["n_development_rows"] == 66
        assert spec["train_positive"] + spec["train_negative"] == len(included)
        assert spec["train_ambiguous_excluded"] == len(excluded)
        assert set(included).isdisjoint(excluded)
        assert set(included) | set(excluded) == set(by_id)
        for example_id in included:
            assert by_id[example_id]["act_states"][act] in {"POSITIVE", "NEGATIVE"}
        for example_id in excluded:
            assert by_id[example_id]["act_states"][act] == "AMBIGUOUS"
        assert spec["train_positive"] == sum(1 for row in development if row["act_states"][act] == "POSITIVE")
        assert spec["train_negative"] == sum(1 for row in development if row["act_states"][act] == "NEGATIVE")


def test_confirmation_never_in_final_training_and_no_confirmation_vectors():
    confirmation = _jsonl(DATA / "confirmation.jsonl")
    conf_ids = {row["example_id"] for row in confirmation}
    conf_families = {row["scenario_family_id"] for row in confirmation}
    for act in ACTS:
        spec = _load(FINAL / "heads" / f"{act}.json")
        trained = set(spec["included_example_ids"]) | set(spec["excluded_ambiguous_example_ids"])
        assert not trained & conf_ids
        assert "confirmation" not in json.dumps(spec["included_example_ids"])
    seal = _load(EXPERIMENT / "freeze_manifest.final_candidate.json")
    freeze = _load(EXPERIMENT / "freeze_manifest.json")
    assert seal["confirmation_accessed"] is False
    assert seal["confirmation_encoded"] is False
    assert seal["confirmation_scored"] is False
    assert seal["confirmation_status"] == "SEALED_UNOPENED"
    assert freeze["confirmation_status"] == "SEALED_UNOPENED"
    assert seal["confirmation_sha256_file_integrity_only"] == CONFIRMATION_SHA
    assert seal["pre_fit_v3_freeze_hash"] == PRE_FIT_CONFIG_HASH
    assert not (DATA / "confirmation_vectors.jsonl").exists()
    assert not any(FINAL.rglob("*confirmation*"))
    for row in confirmation:
        assert row["scenario_family_id"] in conf_families


def test_final_candidate_status_frozen_for_confirmation():
    seal = _load(EXPERIMENT / "freeze_manifest.final_candidate.json")
    assert _sha(EXPERIMENT / "freeze_manifest.final_candidate.json") == FINAL_CANDIDATE_SEAL_SHA
    assert seal["final_candidate_status"] == "FROZEN_FOR_CONFIRMATION"
    assert seal["c_not_recomputed"] is True
    assert seal["thresholds_not_recomputed"] is True
    assert seal["oof_not_recomputed"] is True
    assert seal["sklearn_version_required_for_pickle_deserialization"] == "1.6.1"
    assert seal["python_version"].startswith("3.13")
    assert seal["python_313_scientific_blocker"] is False
