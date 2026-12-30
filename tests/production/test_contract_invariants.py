import json
import shutil
import subprocess
import sys
from pathlib import Path

from tests.helpers.support import INPUT_DIR, ROOT, load_jsonl, run_pipeline, write_jsonl


VALIDATOR = ROOT / "tools" / "validate_submission.py"

SEMANTIC_FILES = (
    "party_assignments.jsonl",
    "canonical_parties.jsonl",
    "possible_same_party.jsonl",
    "message_participants.jsonl",
    "tone_observations.jsonl",
    "relationship_tone_profiles.jsonl",
    "relationship_edges.jsonl",
    "authored_region_report.jsonl",
)


def validate(output_dir: Path, input_dir: Path = INPUT_DIR):
    return subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(input_dir),
            str(output_dir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )


def test_missing_and_duplicate_occurrence_assignments_fail_validation(tmp_path):
    clean = tmp_path / "clean"
    run_pipeline(clean)

    assignments = load_jsonl(clean / "party_assignments.jsonl")
    assert assignments

    missing = tmp_path / "missing"
    shutil.copytree(clean, missing)
    write_jsonl(
        missing / "party_assignments.jsonl",
        assignments[1:],
    )

    missing_result = validate(missing)

    assert missing_result.returncode == 1
    assert "OCCURRENCE_UNASSIGNED" in missing_result.stdout

    duplicate = tmp_path / "duplicate"
    shutil.copytree(clean, duplicate)
    write_jsonl(
        duplicate / "party_assignments.jsonl",
        assignments + [assignments[0]],
    )

    duplicate_result = validate(duplicate)

    assert duplicate_result.returncode == 1
    assert "OCCURRENCE_ASSIGNED_TWICE" in duplicate_result.stdout


def test_scope_propagation_has_live_multi_address_merge(tmp_path):
    output = tmp_path / "output"
    run_pipeline(output)

    validation = validate(output)
    assert validation.returncode == 0, validation.stdout + validation.stderr

    parties = load_jsonl(output / "canonical_parties.jsonl")

    # Liveness: zero scope violations is meaningful only if the resolver
    # actually performed at least one genuine multi-address human merge.
    merged_people = [
        party
        for party in parties
        if party.get("party_kind") == "PERSON"
        and len(party.get("addresses") or []) > 1
    ]
    assert merged_people, "expected at least one multi-address PERSON merge"

    dumped = subprocess.run(
        [
            sys.executable,
            str(VALIDATOR),
            str(INPUT_DIR),
            "--dump-occurrences",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )

    occurrence_scope = {}
    for line in dumped.stdout.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        occurrence_scope[row["occurrence_id"]] = row

    for party in parties:
        member_ids = party.get("member_occurrence_ids") or []
        scopes = [
            occurrence_scope[oid]
            for oid in member_ids
            if oid in occurrence_scope
        ]
        assert scopes

        org_ids = {row["org_id"] for row in scopes}
        assert org_ids == {party["org_id"]}

        workspace_ids = {row["workspace_id"] for row in scopes}

        if len(workspace_ids) == 1:
            assert party.get("workspace_id") == next(iter(workspace_ids))
        else:
            # Canonical identity may legitimately span workspaces.
            # In that case workspace scope must not be fabricated.
            assert party.get("workspace_id") is None


def test_restamped_or_cross_workspace_scope_fails_validation(tmp_path):
    clean = tmp_path / "clean"
    run_pipeline(clean)
    assert validate(clean).returncode == 0

    for name in ("message_participants.jsonl", "tone_observations.jsonl"):
        restamped = tmp_path / name
        shutil.copytree(clean, restamped)
        rows = load_jsonl(restamped / name)
        workspaces = sorted({row["workspace_id"] for row in rows})
        assert len(workspaces) == 2
        rows[0]["workspace_id"] = next(w for w in workspaces if w != rows[0]["workspace_id"])
        write_jsonl(restamped / name, rows)

        result = validate(restamped)
        assert result.returncode == 1
        assert "SCOPE_MISMATCH" in result.stdout

    # The same ordered dyad exists in both workspaces; a profile must not
    # borrow the other workspace's scored observations.
    profiles = load_jsonl(clean / "relationship_tone_profiles.jsonl")
    by_dyad = {}
    for profile in profiles:
        by_dyad.setdefault((profile["from_party_id"], profile["to_party_id"]), []).append(profile)
    target, donor = next(rows for rows in by_dyad.values() if len(rows) == 2)
    assert target["workspace_id"] != donor["workspace_id"]
    target["provenance"]["message_ids"] = sorted(
        target["provenance"]["message_ids"] + donor["provenance"]["message_ids"][:1]
    )
    target["n_scored_messages"] = len(target["provenance"]["message_ids"])

    borrowed = tmp_path / "borrowed"
    shutil.copytree(clean, borrowed)
    write_jsonl(borrowed / "relationship_tone_profiles.jsonl", profiles)

    result = validate(borrowed)
    assert result.returncode == 1
    assert "PROFILE_SCOPE_MISMATCH" in result.stdout


def test_tone_in_identity_layer_fails_validation(tmp_path):
    clean = tmp_path / "clean"
    run_pipeline(clean)

    corrupted = tmp_path / "corrupted"
    shutil.copytree(clean, corrupted)

    parties = load_jsonl(corrupted / "canonical_parties.jsonl")
    assert parties

    parties[0]["tone"] = {
        "warmth": 5,
    }
    write_jsonl(
        corrupted / "canonical_parties.jsonl",
        parties,
    )

    result = validate(corrupted)

    assert result.returncode == 1
    assert "TONE_LEAKED_INTO_IDENTITY_LAYER" in result.stdout


def test_pipeline_is_deterministic_and_input_order_independent(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    run_pipeline(first)
    run_pipeline(second)

    for filename in SEMANTIC_FILES:
        assert (first / filename).read_bytes() == (second / filename).read_bytes()

    shuffled_input = tmp_path / "input_shuffled"
    shutil.copytree(INPUT_DIR, shuffled_input)

    ledger_path = shuffled_input / "source_ledger.jsonl"
    ledger_lines = [
        line
        for line in ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Reverse instead of random shuffle so the test itself is deterministic.
    ledger_path.write_text(
        "\n".join(reversed(ledger_lines)) + "\n",
        encoding="utf-8",
    )

    shuffled_output = tmp_path / "shuffled_output"
    run_pipeline(shuffled_output, shuffled_input)

    for filename in SEMANTIC_FILES:
        assert (
            first / filename
        ).read_bytes() == (
            shuffled_output / filename
        ).read_bytes()
