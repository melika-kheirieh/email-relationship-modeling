from submission.src.thread_resolution import (
    audience_completeness,
    normalized_subject,
)
from tests.helpers.threading import make_message, run_threads


def test_stacked_localized_subject_prefixes_normalize():
    assert normalized_subject("RE: Antw: Fwd: Project update") == "project update"


def test_valid_in_reply_to_is_used():
    a = make_message(mid="a", subject="Matter", sender="alice@example.test", to="bob@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000")
    b = make_message(mid="b", subject="Re: Matter", sender="bob@example.test", to="alice@example.test", date="Fri, 1 Aug 2026 10:00:00 +0000", irt="a")
    roots, reply, evidence = run_threads([
        {"mid":"a","msg":a,"from":["alice@example.test"],"to":["bob@example.test"]},
        {"mid":"b","msg":b,"from":["bob@example.test"],"to":["alice@example.test"]},
    ])
    assert roots["a"] == roots["b"]
    assert reply["b"] == "a"
    assert evidence["b"] == "HEADER"


def test_wrong_in_reply_to_falls_back_to_valid_reference():
    good = make_message(mid="good", subject="Matter", sender="alice@example.test", to="bob@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000")
    wrong = make_message(mid="wrong", subject="Other", sender="carol@example.test", to="dave@example.test", date="Fri, 1 Aug 2026 08:00:00 +0000")
    child = make_message(mid="child", subject="Re: Matter", sender="bob@example.test", to="alice@example.test", date="Fri, 1 Aug 2026 10:00:00 +0000", irt="wrong", refs=["good"])
    roots, reply, evidence = run_threads([
        {"mid":"good","msg":good,"from":["alice@example.test"],"to":["bob@example.test"]},
        {"mid":"wrong","msg":wrong,"from":["carol@example.test"],"to":["dave@example.test"]},
        {"mid":"child","msg":child,"from":["bob@example.test"],"to":["alice@example.test"]},
    ])
    assert roots["child"] == roots["good"]
    assert roots["child"] != roots["wrong"]
    assert reply["child"] == "good"
    assert evidence["child"] == "HEADER"


def test_truncated_references_can_attach_to_known_ancestor():
    root = make_message(mid="root", subject="Matter", sender="alice@example.test", to="bob@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000")
    child = make_message(mid="child", subject="Re: Matter", sender="bob@example.test", to="alice@example.test", date="Fri, 1 Aug 2026 11:00:00 +0000", refs=["missing", "root"])
    roots, reply, evidence = run_threads([
        {"mid":"root","msg":root,"from":["alice@example.test"],"to":["bob@example.test"]},
        {"mid":"child","msg":child,"from":["bob@example.test"],"to":["alice@example.test"]},
    ])
    assert roots["child"] == roots["root"]
    assert reply["child"] == "root"
    assert evidence["child"] == "HEADER"


def test_missing_headers_fall_back_to_subject_and_participants():
    root = make_message(mid="root", subject="Matter", sender="alice@example.test", to="bob@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000")
    child = make_message(mid="child", subject="RE: Matter", sender="bob@example.test", to="alice@example.test", date="Fri, 1 Aug 2026 10:00:00 +0000")
    roots, reply, evidence = run_threads([
        {"mid":"root","msg":root,"from":["alice@example.test"],"to":["bob@example.test"]},
        {"mid":"child","msg":child,"from":["bob@example.test"],"to":["alice@example.test"]},
    ])
    assert roots["child"] == roots["root"]
    assert evidence["child"] == "SUBJECT_PARTICIPANT"


def test_bounded_subject_extension_is_time_proximity_fallback():
    root = make_message(mid="root", subject="Room plan 2031-7788", sender="alice@example.test", to="bob@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000")
    child = make_message(mid="child", subject="Room plan 2031-7788 - variance", sender="bob@example.test", to="alice@example.test", date="Tue, 5 Aug 2026 09:00:00 +0000")
    roots, reply, evidence = run_threads([
        {"mid":"root","msg":root,"from":["alice@example.test"],"to":["bob@example.test"]},
        {"mid":"child","msg":child,"from":["bob@example.test"],"to":["alice@example.test"]},
    ])
    assert roots["child"] == roots["root"]
    assert evidence["child"] == "TIME_PROXIMITY"


def test_repeated_automatic_subjects_are_not_fallback_threaded():
    a = make_message(mid="a", subject="Out of office", sender="bob@example.test", to="alice@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000", auto="auto-replied")
    b = make_message(mid="b", subject="Out of office", sender="bob@example.test", to="alice@example.test", date="Sat, 2 Aug 2026 09:00:00 +0000", auto="auto-replied")
    roots, _, evidence = run_threads([
        {"mid":"a","msg":a,"from":["bob@example.test"],"to":["alice@example.test"]},
        {"mid":"b","msg":b,"from":["bob@example.test"],"to":["alice@example.test"]},
    ])
    assert roots["a"] != roots["b"]
    assert evidence["b"] == "NONE"


def test_corrupt_cross_workspace_header_is_rejected():
    a = make_message(mid="a", subject="Matter", sender="alice@example.test", to="bob@example.test", date="Fri, 1 Aug 2026 09:00:00 +0000")
    b = make_message(mid="b", subject="Re: Matter", sender="bob@example.test", to="alice@example.test", date="Fri, 1 Aug 2026 10:00:00 +0000", irt="a")
    roots, reply, evidence = run_threads([
        {"mid":"a","msg":a,"from":["alice@example.test"],"to":["bob@example.test"],"ws":"ws_a"},
        {"mid":"b","msg":b,"from":["bob@example.test"],"to":["alice@example.test"],"ws":"ws_b"},
    ])
    assert roots["a"] != roots["b"]
    assert reply["b"] is None
    assert evidence["b"] == "NONE"


def test_corrupt_reply_header_and_subject_collision_do_not_join_unrelated_threads():
    first = make_message(
        mid="first",
        subject="Quarterly matter",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    collision = make_message(
        mid="collision",
        subject="Re: Quarterly matter",
        sender="carol@example.test",
        to="dave@example.test",
        date="Fri, 1 Aug 2026 10:00:00 +0000",
    )
    collision["In-Reply-To"] = "<unknown@example.test>"
    valid = make_message(
        mid="valid",
        subject="Re: Quarterly matter",
        sender="bob@example.test",
        to="alice@example.test",
        date="Fri, 1 Aug 2026 11:00:00 +0000",
        irt="first",
    )

    roots, reply, evidence = run_threads([
        {"mid": "first", "msg": first, "from": ["alice@example.test"], "to": ["bob@example.test"]},
        {"mid": "collision", "msg": collision, "from": ["carol@example.test"], "to": ["dave@example.test"]},
        {"mid": "valid", "msg": valid, "from": ["bob@example.test"], "to": ["alice@example.test"]},
    ])

    assert roots["collision"] != roots["first"]
    assert reply["collision"] is None
    assert evidence["collision"] == "NONE"
    assert roots["valid"] == roots["first"]
    assert reply["valid"] == "first"
    assert evidence["valid"] == "HEADER"


def test_same_subject_same_participants_close_time_without_headers_stays_split():
    first = make_message(
        mid="first",
        subject="Project update",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    second = make_message(
        mid="second",
        subject="Project update",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 10:00:00 +0000",
    )

    roots, reply, evidence = run_threads([
        {"mid": "first", "msg": first, "from": ["alice@example.test"], "to": ["bob@example.test"]},
        {"mid": "second", "msg": second, "from": ["alice@example.test"], "to": ["bob@example.test"]},
    ])

    assert roots["first"] != roots["second"]
    assert reply["second"] is None
    assert evidence["second"] == "NONE"


def test_misleading_in_reply_to_cannot_override_newer_valid_reference():
    old = make_message(
        mid="old",
        subject="Project update",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    current_root = make_message(
        mid="current-root",
        subject="Project update",
        sender="alice@example.test",
        to="bob@example.test",
        date="Sat, 15 Aug 2026 09:00:00 +0000",
    )
    reply = make_message(
        mid="reply",
        subject="Re: Project update",
        sender="bob@example.test",
        to="alice@example.test",
        date="Sat, 15 Aug 2026 10:00:00 +0000",
        irt="old",
        refs=["current-root"],
    )

    roots, reply_to, evidence = run_threads([
        {"mid": "old", "msg": old, "from": ["alice@example.test"], "to": ["bob@example.test"]},
        {"mid": "current-root", "msg": current_root, "from": ["alice@example.test"], "to": ["bob@example.test"]},
        {"mid": "reply", "msg": reply, "from": ["bob@example.test"], "to": ["alice@example.test"]},
    ])

    assert roots["reply"] == roots["current-root"]
    assert roots["reply"] != roots["old"]
    assert reply_to["reply"] == "current-root"
    assert evidence["reply"] == "HEADER"


def test_subject_collision_same_participants_after_gap_stays_split_without_headers():
    first = make_message(
        mid="first",
        subject="Quarterly review",
        sender="alice@example.test",
        to="bob@example.test",
        date="Fri, 1 Aug 2026 09:00:00 +0000",
    )
    second = make_message(
        mid="second",
        subject="Quarterly review",
        sender="bob@example.test",
        to="alice@example.test",
        date="Thu, 10 Sep 2026 09:00:00 +0000",
    )

    roots, reply, evidence = run_threads([
        {"mid": "first", "msg": first, "from": ["alice@example.test"], "to": ["bob@example.test"]},
        {"mid": "second", "msg": second, "from": ["bob@example.test"], "to": ["alice@example.test"]},
    ])

    assert roots["first"] != roots["second"]
    assert reply["second"] is None
    assert evidence["second"] == "NONE"


def test_mailbox_owner_missing_from_headers_marks_bcc_suspected():
    assert audience_completeness(
        "owner@example.test",
        {"sender@example.test", "visible@example.test"},
    ) == "INCOMPLETE_BCC_SUSPECTED"


def test_mailbox_owner_visible_is_complete_and_empty_owner_unknown():
    assert audience_completeness(
        "owner@example.test",
        {"sender@example.test", "owner@example.test"},
    ) == "COMPLETE"
    assert audience_completeness("", {"sender@example.test"}) == "UNKNOWN"
