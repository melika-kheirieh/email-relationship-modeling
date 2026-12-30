"""Shared low-level primitives for existing automated-message classifiers."""

from __future__ import annotations

import re
from collections.abc import Iterable


AUTO_LOCAL_RE = re.compile(
    r"(^|[._-])(no[-_]?reply|noreply|mailer[-_]?daemon|postmaster)([._-]|$)",
    re.IGNORECASE,
)

SHARED_AUTO_MARKERS = (
    "out of office",
    "automatic reply",
    "auto-reply",
    "autoreply",
    "afwezigheidsbericht",
    "automatisch antwoord",
    "réponse automatique",
    "absence du bureau",
    "delivery status notification",
    "undeliverable",
    "delivery failure",
)


def is_automated_message(
    *,
    auto_submitted: str,
    precedence: str,
    is_delivery_report: bool,
    sender_locals: Iterable[str],
    marker_text: str,
    markers: tuple[str, ...],
) -> bool:
    """Apply conditions shared by production and threading-specific wrappers.

    Callers retain their existing input normalization, content-type semantics,
    sender scope, marker scope, and marker set.
    """
    if auto_submitted and auto_submitted != "no":
        return True
    if precedence in {"bulk", "list", "junk"}:
        return True
    if is_delivery_report:
        return True
    if any(AUTO_LOCAL_RE.search(local) for local in sender_locals):
        return True
    return any(marker in marker_text for marker in markers)
