import json
import shutil
import subprocess
import sys
from itertools import combinations

from tests.helpers import ROOT
from tests.helpers.support import load_jsonl, run_pipeline, write_jsonl
from unittest.mock import patch

import pytest

from tools.run_submission import (
    normalized_peak_rss_bytes,
    public_evaluation,
)


RUNNER = ROOT / "tools" / "run_submission.py"
VALIDATOR = ROOT / "tools" / "validate_submission.py"
INPUT_DIR = ROOT / "data" / "input"


def _write_self_labels(labels_dir, output_dir):
    """Label the demo messages with the pipeline's own predictions.

    This exercises label loading, scoring and reporting. Agreement is perfect by
    construction, so it says nothing about quality.
    """
    labels_dir.mkdir()
    tones = load_jsonl(output_dir / "tone_observations.jsonl")
    write_jsonl(
        labels_dir / "public_tone_labels.jsonl",
        [
            {key: row[key] for key in ("message_id", "org_id", "verdict", "tone", "acts", "language")}
            | {"masked_axes": []}
            for row in tones
        ],
    )

    party_of = {
        row["occurrence_id"]: row["party_id"]
        for row in load_jsonl(output_dir / "party_assignments.jsonl")
    }
    possible = {
        frozenset((row["left_party_id"], row["right_party_id"]))
        for row in load_jsonl(output_dir / "possible_same_party.jsonl")
    }
    write_jsonl(
        labels_dir / "public_party_pairs.jsonl",
        [
            {
                "pair_id": f"pair_{index}",
                "org_id": tones[0]["org_id"],
                "left_occurrence_id": left,
                "right_occurrence_id": right,
                "label": (
                    "SAME_PARTY" if party_of[left] == party_of[right]
                    else "POSSIBLE_SAME_PARTY"
                    if frozenset((party_of[left], party_of[right])) in possible
                    else "DIFFERENT_PARTY"
                ),
            }
            for index, (left, right) in enumerate(combinations(sorted(party_of), 2))
        ],
    )


@pytest.fixture(scope="module")
def self_labels(tmp_path_factory):
    root = tmp_path_factory.mktemp("self_labels")
    run_pipeline(root / "output")
    _write_self_labels(root / "labels", root / "output")
    return root


def test_quality_report_contains_required_diagnostics(tmp_path, self_labels):
    output_dir = tmp_path / "output"

    run = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--input-dir",
            str(INPUT_DIR),
            "--labels-dir",
            str(self_labels / "labels"),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr

    report = json.loads(
        (output_dir / "quality_report.json").read_text(encoding="utf-8")
    )

    coverage = report["coverage"]
    for key in (
        "occurrence_assignment",
        "party_membership",
        "membership_uniqueness",
        "message_participation",
        "tone_observation",
        "evidence_span_validity",
        "profile_provenance_validity",
        "deterministic_hash_agreement",
    ):
        metric = coverage[key]
        assert "numerator" in metric
        assert "denominator" in metric
        assert "rate" in metric

    assert coverage["occurrence_assignment"]["rate"] == 1.0
    assert coverage["party_membership"]["rate"] == 1.0
    assert coverage["membership_uniqueness"]["rate"] == 1.0
    assert coverage["message_participation"]["rate"] == 1.0
    assert coverage["tone_observation"]["rate"] == 1.0
    assert coverage["evidence_span_validity"]["rate"] == 1.0
    assert coverage["profile_provenance_validity"]["rate"] == 1.0
    assert coverage["scope_violations"] == 0
    assert coverage["tone_keys_in_identity_outputs"] == 0
    assert coverage["deterministic_hash_agreement"]["rate"] == 1.0

    assert report["party_diagnostics"]["canonical_party_count"] > 0
    assert report["party_diagnostics"]["unresolved_pairs"]["denominator"] > 0
    assert report["thread_diagnostics"]["thread_count"] > 0

    assert report["prediction_breakdown"]["by_language"]
    assert report["prediction_breakdown"]["by_organisation"]

    assert report["evaluation_breakdown"]["basis"] == "public_reference_labels"
    assert report["evaluation_breakdown"]["per_language"]
    assert report["evaluation_breakdown"]["per_organisation"]

    assert "confusion_matrix" in report["abstention"]
    assert "risk_coverage" in report
    assert "area_under_risk_coverage_curve" in report["risk_coverage"]
    assert "semantic_diff" not in report

    # Counted by hand from the demo messages, not read back from the outputs.
    scored = 25 - 4  # all but three automated notices and a one-word reply
    # Distinct sender -> recipient pairs per workspace, automated mail excluded:
    # studio 4 (Ines-Tomas both ways, T. Wren-Ines, Ines-Joris), outreach 8.
    profiles = 4 + 8

    confidence = report["confidence_ranking"]
    assert confidence["interpretation"] == (
        "deterministic_ordinal_rank_not_probability"
    )
    assert confidence["levels"] == {
        "LOW": 0.46,
        "MEDIUM": 0.58,
        "HIGH": 0.72,
    }
    assert sum(confidence["support_by_level"].values()) == scored
    assert set(confidence["by_reference_language"]) == {"en", "fr", "nl"}
    assert all(
        row["support"] > 0
        for row in confidence["authored_length_tokens_by_level"].values()
    )

    temporal = report["temporal_trend_diagnostics"]
    assert temporal["total_directional_profiles"] == profiles
    assert temporal["profiles_with_enough_scored_samples"] > 0
    assert temporal["profiles_with_valid_temporal_ordering"] > 0
    assert temporal["time_span_days"]["valid_profiles"] == profiles
    assert temporal["eligible_for_numeric_early_late_analysis"] > 0
    assert temporal["production_trend_policy"].startswith("remain_null")
    assert all(
        row["support"] == temporal["eligible_for_numeric_early_late_analysis"]
        for row in temporal["early_late_delta_summary"].values()
    )

    edge_audit = report["relationship_edge_audit"]
    assert edge_audit["candidates_found"] > 0
    assert edge_audit["production_grade_candidates"] == 0
    assert edge_audit["relationship_edges_emitted"] == 0
    assert edge_audit["rejection_reasons"]

    assert report["runtime"]["pipeline_wall_seconds"] > 0
    assert report["runtime"]["peak_rss_bytes"] > 0
    assert report["runtime"]["machine"]["python_version"]
    assert report["external_dependencies"]["used"] is False
    assert "submission/src/profiles.py" in report["configuration_fingerprint_basis"]
    assert "tools/authored_region.py" in report["configuration_fingerprint_basis"]

    validation = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(INPUT_DIR),
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert validation.returncode == 0, validation.stdout + validation.stderr


def test_peak_rss_units_are_normalized_per_platform():
    with patch("tools.run_submission.platform.system", return_value="Darwin"):
        assert normalized_peak_rss_bytes(1234) == 1234
    with patch("tools.run_submission.platform.system", return_value="Linux"):
        assert normalized_peak_rss_bytes(1234) == 1234 * 1024


def test_public_language_subgroups_use_reference_language(tmp_path):
    labels_dir = tmp_path / "labels"
    output_dir = tmp_path / "output"
    labels_dir.mkdir()
    output_dir.mkdir()
    prediction = {
        "message_id": "message-1",
        "language": "en",
        "verdict": "SCORED",
        "tone": {
            "formality": 3,
            "warmth": 3,
            "directness": 3,
            "urgency": 3,
            "deference": 3,
        },
        "acts": [],
    }
    (output_dir / "tone_observations.jsonl").write_text(
        json.dumps(prediction) + "\n",
        encoding="utf-8",
    )
    label = {
        "message_id": "message-1",
        "language": "fr",
        "verdict": "SCORED",
        "tone": prediction["tone"],
        "acts": [],
    }
    (labels_dir / "public_tone_labels.jsonl").write_text(
        json.dumps(label) + "\n",
        encoding="utf-8",
    )
    (labels_dir / "public_party_pairs.jsonl").write_text("", encoding="utf-8")
    (output_dir / "party_assignments.jsonl").write_text("", encoding="utf-8")
    (output_dir / "possible_same_party.jsonl").write_text("", encoding="utf-8")

    result = public_evaluation(
        labels_dir,
        output_dir,
        [prediction],
        assignments=[],
        parties=[],
    )
    by_language = result["per_language_metrics"]

    assert set(by_language) == {"fr"}
    assert by_language["fr"]["per_axis"]["formality"]["n"] == 1


def test_public_language_predicted_distributions_are_subset_scoped(tmp_path):
    labels_dir = tmp_path / "labels"
    output_dir = tmp_path / "output"
    labels_dir.mkdir()
    output_dir.mkdir()

    tone = {
        "formality": 3,
        "warmth": 3,
        "directness": 3,
        "urgency": 3,
        "deference": 3,
    }
    predictions = [
        {
            "message_id": "fr-scored",
            "language": "en",
            "verdict": "SCORED",
            "tone": tone,
            "acts": [],
        },
        {
            "message_id": "fr-abstained",
            "language": "en",
            "verdict": "INSUFFICIENT_EVIDENCE",
            "tone": None,
            "acts": [],
        },
        {
            "message_id": "en-scored-1",
            "language": "fr",
            "verdict": "SCORED",
            "tone": tone,
            "acts": [],
        },
        {
            "message_id": "en-scored-2",
            "language": "fr",
            "verdict": "SCORED",
            "tone": tone,
            "acts": [],
        },
        {
            "message_id": "unlabelled-global-extra",
            "language": "nl",
            "verdict": "SCORED",
            "tone": tone,
            "acts": [],
        },
    ]
    (output_dir / "tone_observations.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in predictions),
        encoding="utf-8",
    )
    labels = [
        {
            "message_id": message_id,
            "language": language,
            "verdict": "SCORED",
            "tone": tone,
            "acts": [],
        }
        for message_id, language in (
            ("fr-scored", "fr"),
            ("fr-abstained", "fr"),
            ("en-scored-1", "en"),
            ("en-scored-2", "en"),
        )
    ]
    (labels_dir / "public_tone_labels.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in labels),
        encoding="utf-8",
    )
    (labels_dir / "public_party_pairs.jsonl").write_text("", encoding="utf-8")
    (output_dir / "party_assignments.jsonl").write_text("", encoding="utf-8")
    (output_dir / "possible_same_party.jsonl").write_text("", encoding="utf-8")

    result = public_evaluation(
        labels_dir,
        output_dir,
        predictions,
        assignments=[],
        parties=[],
    )
    by_language = result["per_language_metrics"]

    for axis in tone:
        assert by_language["fr"]["predicted_distribution"][axis]["n"] == 1
        assert by_language["en"]["predicted_distribution"][axis]["n"] == 2


def _score_cli(labels_dir, output_dir):
    run = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "score_public.py"),
            "--labels-dir",
            str(labels_dir),
            "--output-dir",
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    return run.returncode, json.loads(run.stdout)


def test_scorer_cli_passes_agreement_and_fails_disagreement(tmp_path, self_labels):
    output_dir = self_labels / "output"
    code, result = _score_cli(self_labels / "labels", output_dir)
    assert code == 0
    assert result["pass"] is True
    values = {name: row["value"] for name, row in result["thresholds"].items()}
    assert values == {
        "pair_macro_f1": 1.0,
        "hard_merge_precision": 1.0,
        "mean_axis_mae": 0.0,
        "worst_axis_mae": 0.0,
        "mean_off_by_one": 1.0,
        "acts_macro_f1": 1.0,
        "abstention_f1": 1.0,
        "over_claim_rate": 0.0,
        "coverage_of_scorable": 1.0,
    }

    wrong = tmp_path / "labels"
    shutil.copytree(self_labels / "labels", wrong)
    pairs = load_jsonl(wrong / "public_party_pairs.jsonl")
    for row in pairs:
        if row["label"] == "SAME_PARTY":
            row["label"] = "DIFFERENT_PARTY"
    write_jsonl(wrong / "public_party_pairs.jsonl", pairs)
    labels = load_jsonl(wrong / "public_tone_labels.jsonl")
    for row in labels:
        if row["verdict"] == "SCORED":
            row["tone"] = {axis: 6 - row["tone"][axis] for axis in row["tone"]}
    write_jsonl(wrong / "public_tone_labels.jsonl", labels)

    code, result = _score_cli(wrong, output_dir)
    assert code == 1
    assert result["thresholds"]["hard_merge_precision"]["value"] == 0.0
    assert result["thresholds"]["mean_axis_mae"]["value"] > 0


def test_scorer_metrics_match_hand_calculation(tmp_path):
    def message(name, verdict, tone=None, acts=(), **extra):
        axes = ("formality", "warmth", "directness", "urgency", "deference")
        scores = dict(zip(axes, tone)) if tone else None
        return {"message_id": name, "verdict": verdict, "tone": scores, "acts": list(acts)} | extra

    def pair(left, right, label):
        return {"left_occurrence_id": left, "right_occurrence_id": right, "label": label}

    write_jsonl(tmp_path / "public_tone_labels.jsonl", [
        message("one", "SCORED", (3, 3, 3, 3, 3), ["REQUEST"]),
        message("two", "SCORED", (2, 2, 2, 2, 2), ["APOLOGY"], masked_axes=["warmth"]),
        message("three", "INSUFFICIENT_EVIDENCE"),
        message("four", "INSUFFICIENT_EVIDENCE"),
    ])
    write_jsonl(tmp_path / "tone_observations.jsonl", [
        message("one", "SCORED", (3, 3, 3, 5, 3), ["REQUEST", "FYI"]),
        message("two", "INSUFFICIENT_EVIDENCE"),
        message("three", "SCORED", (3, 3, 3, 3, 3), ["SOCIAL"]),
        message("four", "INSUFFICIENT_EVIDENCE"),
    ])
    write_jsonl(tmp_path / "public_party_pairs.jsonl", [
        pair("a", "b", "SAME_PARTY"),
        pair("a", "c", "DIFFERENT_PARTY"),
        pair("a", "d", "SAME_PARTY"),
        pair("a", "e", "DIFFERENT_PARTY"),
        pair("d", "e", "POSSIBLE_SAME_PARTY"),
    ])
    write_jsonl(tmp_path / "party_assignments.jsonl", [
        {"occurrence_id": occurrence, "party_id": party}
        for occurrence, party in zip("abcde", ("p1", "p1", "p1", "p2", "p3"))
    ])
    write_jsonl(tmp_path / "possible_same_party.jsonl", [
        {"left_party_id": "p2", "right_party_id": "p3"},
    ])

    code, result = _score_cli(tmp_path, tmp_path)
    assert code == 1
    assert {name: row["value"] for name, row in result["thresholds"].items()} == {
        "pair_macro_f1": 0.6667,  # F1 of 1/2, 1/2 and 1
        "hard_merge_precision": 0.5,  # one of two merges is right
        "mean_axis_mae": 1.0,  # 1, 0, 1, 2, 1; a missed message costs 2
        "worst_axis_mae": 2.0,  # urgency
        "mean_off_by_one": 0.5,  # 1/2, 1, 1/2, 0, 1/2
        "acts_macro_f1": 0.1429,  # only REQUEST of the seven acts is right
        "abstention_f1": 0.5,  # one right, one missed, one over-claimed
        "over_claim_rate": 0.5,
        "coverage_of_scorable": 0.5,
    }


def test_missing_labels_are_reported_as_unavailable(tmp_path):
    report = _run_quality_report(
        tmp_path / "output", "--labels-dir", tmp_path / "no-labels"
    )
    assert report["evaluation_breakdown"]["basis"] == "labels_unavailable"


def _run_quality_report(output_dir, *extra_args):
    run = subprocess.run(
        [
            sys.executable,
            str(RUNNER),
            "--input-dir",
            str(INPUT_DIR),
            "--output-dir",
            str(output_dir),
            "--skip-determinism",
            *map(str, extra_args),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return json.loads(
        (output_dir / "quality_report.json").read_text(encoding="utf-8")
    )


@pytest.fixture(scope="module")
def semantic_baseline(tmp_path_factory):
    output_dir = tmp_path_factory.mktemp("semantic_baseline")
    _run_quality_report(output_dir)
    return output_dir


def test_optional_semantic_diff_reports_identical_baseline(
    tmp_path,
    semantic_baseline,
):
    report = _run_quality_report(
        tmp_path / "output",
        "--baseline-output-dir",
        semantic_baseline,
    )

    assert report["semantic_diff"]["summary"] == {
        "files_checked": 8,
        "missing_files": [],
        "records_added": 0,
        "records_removed": 0,
        "records_changed": 0,
        "semantic_change": False,
    }


def test_optional_semantic_diff_reports_changed_record(
    tmp_path,
    semantic_baseline,
):
    changed_baseline = tmp_path / "changed_baseline"
    shutil.copytree(semantic_baseline, changed_baseline)
    tone_path = changed_baseline / "tone_observations.jsonl"
    rows = [
        json.loads(line)
        for line in tone_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows[0]["confidence"] = 0.01
    tone_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    report = _run_quality_report(
        tmp_path / "output",
        "--baseline-output-dir",
        changed_baseline,
    )
    semantic_diff = report["semantic_diff"]

    assert semantic_diff["summary"]["records_changed"] == 1
    assert semantic_diff["summary"]["semantic_change"] is True
    changed = semantic_diff["files"]["tone_observations.jsonl"]["changed"]
    confidence_change = changed[0]["changes"]
    assert len(confidence_change) == 1
    assert confidence_change[0]["path"] == "confidence"
    assert confidence_change[0]["before"] == 0.01
    assert isinstance(confidence_change[0]["after"], float)
