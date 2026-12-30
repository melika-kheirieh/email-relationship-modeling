import hashlib
import json
import subprocess
import sys

import pytest

from submission.src.input_paths import resolve_corpus_path
from submission.src.thread_resolution import (
    _parse_date,
    build_header_mid_index,
)
from tests.helpers.threading import make_message, run_threads
from tests.helpers.support import (
    PIPELINE,
    ROOT,
    load_jsonl,
    run_message_corpus,
    write_jsonl,
)

VALIDATE_INPUTS = ROOT / "tools" / "validate_inputs.py"


def _thread_spec(mid, message, sender, recipient):
    return {
        "mid": mid,
        "msg": message,
        "from": [sender],
        "to": [recipient],
    }


def test_dates_normalize_to_utc_and_unknown_dates_are_safe():
    aware = make_message(
        mid="aware",
        subject="Matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 10:00:00 +0100",
    )
    timezone_less = make_message(
        mid="timezone-less",
        subject="Matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00",
    )
    missing = make_message(
        mid="missing",
        subject="Matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 11:00:00 +0000",
    )
    del missing["Date"]
    invalid = make_message(
        mid="invalid",
        subject="Matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 12:00:00 +0000",
    )
    invalid.replace_header("Date", "not a date")

    parsed_aware = _parse_date(aware)
    parsed_timezone_less = _parse_date(timezone_less)
    assert parsed_aware.isoformat() == "2026-08-01T09:00:00+00:00"
    assert parsed_timezone_less.isoformat() == "2026-08-01T09:00:00+00:00"
    assert _parse_date(missing) is None
    assert _parse_date(invalid) is None

    child = make_message(
        mid="child",
        subject="Re: Matter",
        sender="bob@example.test",
        to="alice@example.test",
        date="Fri, 1 Aug 2026 13:00:00 +0000",
        irt="aware",
    )
    roots, reply, evidence = run_threads([
        _thread_spec("aware", aware, "alice@example.test", "bob@example.test"),
        _thread_spec("timezone-less", timezone_less, "alice@example.test", "bob@example.test"),
        _thread_spec("missing", missing, "alice@example.test", "bob@example.test"),
        _thread_spec("invalid", invalid, "alice@example.test", "bob@example.test"),
        _thread_spec("child", child, "bob@example.test", "alice@example.test"),
    ])
    assert roots["child"] == roots["aware"]
    assert reply["child"] == "aware"
    assert evidence["child"] == "HEADER"


def test_exact_subject_candidate_prefers_known_date_over_unknown_date():
    known = make_message(
        mid="known",
        subject="Matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    unknown = make_message(
        mid="unknown-a",
        subject="Matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="invalid",
    )
    child = make_message(
        mid="unknown-z",
        subject="Re: Matter",
        sender="bob@example.test",
        to="alice@example.test",
        date="invalid",
    )
    roots, reply, evidence = run_threads([
        _thread_spec("known", known, "alice@example.test", "bob@example.test"),
        _thread_spec("unknown-a", unknown, "alice@example.test", "bob@example.test"),
        _thread_spec("unknown-z", child, "bob@example.test", "alice@example.test"),
    ])
    assert roots["unknown-z"] == roots["known"]
    assert reply["unknown-z"] == "known"
    assert evidence["unknown-z"] == "SUBJECT_PARTICIPANT"


def test_subject_drift_candidate_and_normal_ordering_are_deterministic():
    root = make_message(
        mid="a-root",
        subject="Room plan 2031-7788",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 11:00:00 +0100",
    )
    normal = make_message(
        mid="b-normal",
        subject="Re: Room plan 2031-7788",
        sender="bob@example.test",
        to="alice@example.test",
        # A naive date must be interpreted as UTC, rather than compared with
        # the aware root date using the host-local timezone.
        date="Sat, 2 Aug 2026 11:00:00",
    )
    drift = make_message(
        mid="c-drift",
        subject="Room plan 2031-7788 - variance",
        sender="alice@example.test",
        to="bob@example.test",
        date="Sun, 3 Aug 2026 11:00:00 +0000",
    )
    invalid = make_message(
        mid="d-invalid",
        subject="Unrelated matter",
        sender="carol@example.test",
        to="dave@example.test",
        date="not a date",
    )
    specs = [
        _thread_spec("a-root", root, "alice@example.test", "bob@example.test"),
        _thread_spec("b-normal", normal, "bob@example.test", "alice@example.test"),
        _thread_spec("c-drift", drift, "alice@example.test", "bob@example.test"),
        _thread_spec("d-invalid", invalid, "carol@example.test", "dave@example.test"),
    ]
    first = run_threads(specs)
    second = run_threads(list(reversed(specs)))
    assert first == second
    roots, reply, evidence = first
    assert roots["a-root"] == roots["b-normal"] == roots["c-drift"] == "a-root"
    assert reply["b-normal"] == "a-root"
    assert evidence["b-normal"] == "SUBJECT_PARTICIPANT"
    assert reply["c-drift"] == "b-normal"
    assert evidence["c-drift"] == "TIME_PROXIMITY"
    assert roots["d-invalid"] == "d-invalid"
    assert reply["d-invalid"] is None
    assert evidence["d-invalid"] == "NONE"


def test_unique_message_ids_resolve_and_duplicate_ids_are_ambiguous():
    unique = build_header_mid_index({"message-a": "<unique@example.test>"})
    duplicate = build_header_mid_index({
        "message-a": "<duplicate@example.test>",
        "message-b": "<duplicate@example.test>",
    })
    reversed_duplicate = build_header_mid_index({
        "message-b": "<duplicate@example.test>",
        "message-a": "<duplicate@example.test>",
    })
    assert unique == {"<unique@example.test>": "message-a"}
    assert duplicate == {}
    assert reversed_duplicate == duplicate


def test_ambiguous_message_id_cannot_join_an_unrelated_automated_thread():
    first = make_message(
        mid="first",
        subject="Shared topic",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    unrelated = make_message(
        mid="unrelated",
        subject="Other topic",
        sender="carol@example.test",
        to="dave@example.test",
        date="Fri, 1 Aug 2026 09:30:00 +0000",
    )
    child = make_message(
        mid="child",
        subject="Shared topic",
        sender="bob@example.test",
        to="alice@example.test",
        date="Fri, 1 Aug 2026 10:00:00 +0000",
        irt="duplicate",
        auto="auto-replied",
    )
    first.replace_header("Message-ID", "<duplicate@example.test>")
    unrelated.replace_header("Message-ID", "<duplicate@example.test>")

    forward = run_threads([
        _thread_spec("first", first, "alice@example.test", "bob@example.test"),
        _thread_spec("unrelated", unrelated, "carol@example.test", "dave@example.test"),
        _thread_spec("child", child, "bob@example.test", "alice@example.test"),
    ])
    reverse = run_threads([
        _thread_spec("unrelated", unrelated, "carol@example.test", "dave@example.test"),
        _thread_spec("first", first, "alice@example.test", "bob@example.test"),
        _thread_spec("child", child, "bob@example.test", "alice@example.test"),
    ])
    assert forward == reverse
    roots, reply, evidence = forward
    assert roots["child"] not in {roots["first"], roots["unrelated"]}
    assert reply["child"] is None
    assert evidence["child"] == "NONE"


def test_pipeline_duplicate_message_id_headers_are_ambiguous_in_both_ledger_orders(tmp_path):
    duplicate_first = make_message(
        mid="duplicate-first",
        subject="Shared topic",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    duplicate_second = make_message(
        mid="duplicate-second",
        subject="Shared topic",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:30:00 +0000",
    )
    duplicate_first.replace_header("Message-ID", "<duplicate@example.test>")
    duplicate_second.replace_header("Message-ID", "<duplicate@example.test>")
    ambiguous_child = make_message(
        mid="ambiguous-child",
        subject="Re: Shared topic",
        sender="bob@example.test",
        to="alice@example.test",
        date="Fri, 1 Aug 2026 10:00:00 +0000",
        irt="duplicate",
        auto="auto-replied",
    )
    unique_parent = make_message(
        mid="unique-parent",
        subject="Control topic",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 11:00:00 +0000",
    )
    unique_child = make_message(
        mid="unique-child",
        subject="Re: Control topic",
        sender="bob@example.test",
        to="alice@example.test",
        date="Fri, 1 Aug 2026 12:00:00 +0000",
        irt="unique-parent",
    )
    messages = [
        ("msg_0000000000000001", duplicate_first),
        ("msg_0000000000000002", duplicate_second),
        ("msg_0000000000000003", ambiguous_child),
        ("msg_0000000000000004", unique_parent),
        ("msg_0000000000000005", unique_child),
    ]

    def run_in_order(directory, ordered_messages):
        return run_message_corpus(
            directory,
                [
                    {
                        "message_id": message_id,
                        "raw": message.as_bytes(),
                        "source_event_id": f"event_{message_id}",
                    }
                    for message_id, message in ordered_messages
                ],
            default_mailbox_owner="alice@example.test",
        )

    forward_output = run_in_order(tmp_path / "forward", messages)
    reverse_output = run_in_order(tmp_path / "reverse", list(reversed(messages)))
    semantic_names = (
        "party_assignments.jsonl",
        "canonical_parties.jsonl",
        "possible_same_party.jsonl",
        "message_participants.jsonl",
        "tone_observations.jsonl",
        "relationship_tone_profiles.jsonl",
        "relationship_edges.jsonl",
        "authored_region_report.jsonl",
    )
    forward_artifacts = {
        name: load_jsonl(forward_output / name) for name in semantic_names
    }
    reverse_artifacts = {
        name: load_jsonl(reverse_output / name) for name in semantic_names
    }
    assert forward_artifacts == reverse_artifacts

    participants = {
        row["message_id"]: row
        for row in forward_artifacts["message_participants.jsonl"]
    }
    ambiguous = participants["msg_0000000000000003"]
    assert ambiguous["reply_to_message_id"] is None
    assert ambiguous["thread_evidence"] == "NONE"
    assert ambiguous["thread_id"] not in {
        participants["msg_0000000000000001"]["thread_id"],
        participants["msg_0000000000000002"]["thread_id"],
    }

    control = participants["msg_0000000000000005"]
    assert control["reply_to_message_id"] == "msg_0000000000000004"
    assert control["thread_evidence"] == "HEADER"
    assert control["thread_id"] == participants["msg_0000000000000004"]["thread_id"]


def test_corpus_path_resolver_allows_nested_paths_and_rejects_escapes(tmp_path):
    input_root = tmp_path / "input"
    corpus = input_root / "corpus"
    nested = corpus / "nested"
    nested.mkdir(parents=True)
    (corpus / "example.eml").write_bytes(b"example")
    (nested / "deep.eml").write_bytes(b"deep")

    assert resolve_corpus_path(input_root, "corpus/example.eml") == (corpus / "example.eml").resolve()
    assert resolve_corpus_path(input_root, "corpus/nested/deep.eml") == (nested / "deep.eml").resolve()
    with pytest.raises(ValueError, match="traversal"):
        resolve_corpus_path(input_root, "corpus/../../outside.eml")
    with pytest.raises(ValueError, match="relative path"):
        resolve_corpus_path(input_root, str(tmp_path / "outside.eml"))


def test_corpus_path_resolver_rejects_symlink_escape_when_supported(tmp_path):
    input_root = tmp_path / "input"
    corpus = input_root / "corpus"
    corpus.mkdir(parents=True)
    outside = tmp_path / "outside.eml"
    outside.write_bytes(b"outside")
    link = corpus / "link.eml"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable in this test environment")
    with pytest.raises(ValueError, match="outside"):
        resolve_corpus_path(input_root, "corpus/link.eml")


def test_direct_pipeline_execution_enforces_corpus_confinement(tmp_path):
    input_root = tmp_path / "input"
    (input_root / "corpus").mkdir(parents=True)
    raw = b"From: a@example.test\r\nTo: b@example.test\r\n\r\nbody\r\n"
    row = {
        "message_id": "msg_fixture_path",
        "source_event_id": "event_fixture_path",
        "org_id": "org_fixture",
        "workspace_id": "ws_fixture",
        "eml_path": "corpus/../../outside.eml",
        "eml_sha256": hashlib.sha256(raw).hexdigest(),
        "source_system": "fixture",
        "mailbox_owner_address": "b@example.test",
    }
    write_jsonl(input_root / "source_ledger.jsonl", [row])
    validation = subprocess.run(
        [sys.executable, str(VALIDATE_INPUTS), str(input_root)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert validation.returncode == 1
    assert any(
        finding["code"] == "PATH_ESCAPE"
        for finding in json.loads(validation.stdout)["findings"]
    )

    result = subprocess.run(
        [sys.executable, str(PIPELINE), "--input-dir", str(input_root), "--output-dir", str(tmp_path / "output")],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "input path rejected" in result.stderr
    assert "traversal" in result.stderr


@pytest.mark.parametrize("from_header", [None, "undisclosed-recipients:;"])
def test_senderless_message_is_rejected_instead_of_inventing_a_party(tmp_path, from_header):
    input_root = tmp_path / "input"
    (input_root / "corpus").mkdir(parents=True)
    headers = b"" if from_header is None else f"From: {from_header}\r\n".encode()
    messages = {
        "msg_00000000000000a1": headers + b"To: b@example.test\r\nSubject: s\r\n\r\n"
        b"Please confirm the hearing date by Friday, thank you.\r\n",
        "msg_00000000000000a2": b"From: a@example.test\r\nTo: b@example.test\r\nSubject: s\r\n\r\n"
        b"Please confirm the hearing date by Friday, thank you.\r\n",
    }
    rows = []
    for index, (mid, raw) in enumerate(messages.items()):
        (input_root / "corpus" / f"{mid}.eml").write_bytes(raw)
        rows.append({
            "message_id": mid,
            "source_event_id": f"event_fixture_{index}",
            "org_id": "org_fixture",
            "workspace_id": "ws_fixture",
            "eml_path": f"corpus/{mid}.eml",
            "eml_sha256": hashlib.sha256(raw).hexdigest(),
            "source_system": "fixture",
            "mailbox_owner_address": "b@example.test",
        })
    write_jsonl(input_root / "source_ledger.jsonl", rows)

    validation = subprocess.run(
        [sys.executable, str(VALIDATE_INPUTS), str(input_root)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert validation.returncode == 1
    findings = json.loads(validation.stdout)["findings"]
    assert [f["file"] for f in findings if f["code"] == "MISSING_FROM_ADDRESS"] == [
        "corpus/msg_00000000000000a1.eml"
    ]

    output = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(PIPELINE), "--input-dir", str(input_root), "--output-dir", str(output)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "without a From address" in result.stderr
    assert "msg_00000000000000a1" in result.stderr
    assert not (output / "message_participants.jsonl").exists()
