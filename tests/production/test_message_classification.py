from email.message import EmailMessage

from submission.src.pipeline import is_automated
from submission.src.thread_resolution import _is_automated_for_threading


def _message(*, subject: str = "Routine update") -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = subject
    message.set_content("Routine body")
    return message


def test_shared_automation_conditions_remain_true_at_both_call_sites():
    message = _message(subject="Automatic reply")

    assert is_automated(
        message,
        "sender@example.test",
        str(message["Subject"]),
        "Routine body",
    )
    assert _is_automated_for_threading(
        message,
        {"sender@example.test"},
    )


def test_pipeline_only_authored_marker_does_not_change_threading_behavior():
    message = _message()
    authored = "Your message could not be delivered."

    assert is_automated(
        message,
        "sender@example.test",
        str(message["Subject"]),
        authored,
    )
    assert not _is_automated_for_threading(
        message,
        {"sender@example.test"},
    )


def test_call_site_specific_header_normalization_remains_distinct():
    message = _message()
    message["Auto-Submitted"] = " no "

    assert is_automated(
        message,
        "sender@example.test",
        str(message["Subject"]),
        "Routine body",
    )
    assert not _is_automated_for_threading(
        message,
        {"sender@example.test"},
    )
