"""Keep the published historical metrics and code provenance accurate."""

import json

from submission.src.pipeline import configuration_fingerprint
from tests.helpers import ROOT

EVALUATION = ROOT / "docs" / "evaluation"
REPORT = EVALUATION / "historical_quality_report.json"


def test_provenance_page_describes_this_inference_code():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    provenance = (EVALUATION / "README.md").read_text(encoding="utf-8")
    fingerprint, basis = configuration_fingerprint()

    assert report["configuration_fingerprint_basis"] == basis
    assert f"| `{report['configuration_fingerprint']}` | Produced the report |" in provenance
    # If inference code changes on purpose, its equivalence to the historical run
    # is no longer established: say so on that page before updating the value.
    assert f"| This release | `{fingerprint}` |" in provenance


def test_readme_quotes_the_historical_report_exactly():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    party, tone = report["party_metrics"], report["tone_metrics"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    for label, value in (
        ("Identity pair 3-class macro-F1", party["pair_macro_f1"]),
        ("Hard-merge precision", party["hard_merge_precision"]),
        ("Mean per-axis MAE (abstention-penalised)", tone["mean_axis_mae"]),
        ("Worst-axis MAE", tone["worst_axis_mae"]),
        ("Mean per-axis off-by-one accuracy", tone["mean_off_by_one"]),
        ("Acts macro-F1", tone["acts_macro_f1"]),
        ("Abstention F1", tone["abstention"]["f1"]),
        ("Over-claim rate", tone["abstention"]["over_claim_rate"]),
        ("Coverage of scorable messages", tone["abstention"]["coverage_of_scorable"]),
    ):
        row = next(line for line in readme.splitlines() if line.startswith(f"| {label} |"))
        assert row.split("|")[-2].strip() == f"{value:.4f}"


def test_readme_example_matches_the_committed_output():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    example = json.loads(readme.split("```json\n", 1)[1].split("```", 1)[0])
    outputs = (ROOT / "submission" / "output" / "tone_observations.jsonl").read_text(encoding="utf-8")
    [actual] = [
        row for row in map(json.loads, outputs.splitlines())
        if row["message_id"] == example["message_id"]
    ]
    assert example == {key: actual[key] for key in example}
