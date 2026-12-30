"""Exercise source-aligned evidence validation through the actual CLI."""

import json
import shutil
import subprocess
import sys

import pytest

from tests.helpers import ROOT
from tests.helpers.support import load_jsonl, run_pipeline, write_jsonl
from tools.authored_region import not_authored_spans, text_part

INPUT = ROOT / "data" / "input"
VALIDATOR = ROOT / "tools" / "validate_submission.py"


@pytest.fixture(scope="module")
def valid_outputs(tmp_path_factory):
    # Runtime reports are excluded from the Docker source copy. Generate a
    # complete valid fixture through the production CLI, without local caches.
    output = tmp_path_factory.mktemp("valid-evidence") / "output"
    run_pipeline(output)
    return output


@pytest.fixture
def output_copy(tmp_path, valid_outputs):
    output = tmp_path / "output"
    shutil.copytree(valid_outputs, output)
    return output


def validate(output):
    result = subprocess.run(
        [sys.executable, str(VALIDATOR), str(INPUT), str(output)],
        cwd=ROOT, text=True, capture_output=True,
    )
    assert result.stdout, result.stderr
    return result, json.loads(result.stdout)


def evidence_source(row):
    ledger = load_jsonl(INPUT / "source_ledger.jsonl")
    item = next(item for item in ledger if item["message_id"] == row["message_id"])
    return text_part((INPUT / item["eml_path"]).read_bytes())


def assert_finding(output, code, mid):
    result, report = validate(output)
    assert result.returncode == 1, result.stdout + result.stderr
    assert report["status"] == "FAIL"
    findings = [f for f in report["findings"] if f["code"] == code]
    assert findings, report
    assert any(f["file"] == "tone_observations.jsonl" and mid in f["detail"] for f in findings)


def test_valid_source_aligned_evidence_passes_validator_entry_point(output_copy):
    rows = load_jsonl(output_copy / "tone_observations.jsonl")
    row = next(row for row in rows if row.get("evidence"))
    ref, body = evidence_source(row)
    for evidence in row["evidence"]:
        assert evidence["part_ref"] == ref
        assert evidence["quote"] == body[evidence["span_start"]:evidence["span_end"]]
    result, report = validate(output_copy)
    assert result.returncode == 0, result.stdout + result.stderr
    assert report["status"] == "PASS"
    assert report["findings"] == []


@pytest.mark.parametrize(
    ("field", "replacement", "code"),
    [
        ("quote", "Fabricated quotation never present in the source message.", "EVIDENCE_QUOTE_MISMATCH"),
        ("part_ref", "application/x-nonexistent", "EVIDENCE_PART_REF_MISMATCH"),
    ],
)
def test_fabricated_evidence_fails_validator_entry_point(output_copy, field, replacement, code):
    rows = load_jsonl(output_copy / "tone_observations.jsonl")
    row = next(row for row in rows if row.get("evidence"))
    ref, body = evidence_source(row)
    evidence = row["evidence"][0]
    assert 0 <= evidence["span_start"] < evidence["span_end"] <= len(body)
    assert replacement not in body if field == "quote" else replacement != ref
    evidence[field] = replacement
    write_jsonl(output_copy / "tone_observations.jsonl", rows)

    assert_finding(output_copy, code, row["message_id"])


def test_out_of_range_evidence_remains_rejected(output_copy):
    rows = load_jsonl(output_copy / "tone_observations.jsonl")
    row = next(row for row in rows if row.get("evidence"))
    _, body = evidence_source(row)
    row["evidence"][0]["span_end"] = len(body) + 1
    write_jsonl(output_copy / "tone_observations.jsonl", rows)

    assert_finding(output_copy, "EVIDENCE_SPAN_OUT_OF_RANGE", row["message_id"])


def test_exact_quote_inside_boilerplate_remains_rejected(output_copy):
    rows = load_jsonl(output_copy / "tone_observations.jsonl")
    for row in rows:
        if not row.get("evidence"):
            continue
        ref, body = evidence_source(row)
        spans = not_authored_spans(body)
        if spans:
            start, end = spans[0]
            row["evidence"] = [{"part_ref": ref, "span_start": start, "span_end": end, "quote": body[start:end]}]
            break
    else:
        pytest.fail("expected a scored corpus message with quoted or boilerplate text")
    write_jsonl(output_copy / "tone_observations.jsonl", rows)

    assert_finding(output_copy, "EVIDENCE_SPAN_IN_QUOTED_REGION", row["message_id"])
