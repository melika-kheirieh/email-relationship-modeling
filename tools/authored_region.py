#!/usr/bin/env python3
"""Conservative authored/quoted boundary detection.

THIS IS A FLOOR, NOT THE REQUIRED ALGORITHM.

It flags only regions that are unambiguously quoted or boilerplate. Real
messages are harder than this, and you are expected to do better -- see
`docs/TASK_SPEC.md` section 7. Its only contract is negative: an evidence span
you submit must not intersect a region this module marks as NOT authored. If
your own boundary detection is better than this one, you will never notice
this file.

Used by `validate_submission.py` (evidence-span check) and by
`score_public.py` (quoted-contamination diagnostic).
"""

from __future__ import annotations

import re
from email import policy
from email.parser import BytesParser

# Quote openers. Deliberately narrow: each of these is a boundary no
# reasonable reader would dispute.
_QUOTE_HEAD = re.compile(
    r"^\s*(?:"
    r"-{2,}\s*(?:Original Message|Oorspronkelijk bericht|Message d'origine)\s*-{2,}"
    r"|(?:On|Op|Le)\s.{0,120}?\s(?:wrote|schreef|a écrit)\s*:"
    r"|Begin forwarded message\s*:"
    r"|-{2,}\s*Forwarded message\s*-{2,}"
    r")\s*$",
    re.IGNORECASE,
)

# RFC 3676 signature separator, and the ruler this corpus uses before a
# disclaimer. Both are boilerplate, not authored prose.
_SIG_SEP = re.compile(r"^-- ?$")
_DISCLAIMER_RULE = re.compile(r"^_{20,}$")

_ANGLE_QUOTE = re.compile(r"^\s*>")


def _eligible_body_parts(part):
    """Yield current-message leaves, pruning attachment and message subtrees.

    A named leaf (``filename=`` or legacy ``name=``) is a file even when its
    disposition is ``inline`` or absent, so it never supplies the body.
    """
    if part.get_content_disposition() == "attachment" or \
            part.get_content_maintype() == "message":
        return
    if part.get_content_maintype() == "multipart":
        for child in part.iter_parts():
            yield from _eligible_body_parts(child)
    elif part.get_filename() is None:
        yield part


def text_part(raw: bytes) -> tuple[str, str]:
    """Return (part_ref, decoded text) for the eligible current-message body.

    Prefer the first eligible `text/plain` part; fall back to the first eligible
    `text/html` part with tags stripped. Attachment subtrees and nested messages
    never supply the outer message's body, including inline forwarded messages.
    For divergent `multipart/alternative` parts, plain text is scored, as stated
    in `docs/TASK_SPEC.md` section 7. Named inline or legacy `name=` text files
    are attachments, not body candidates. Decoding and HTML source offsets are
    unchanged.
    """
    msg = BytesParser(policy=policy.default).parsebytes(raw)
    html_part = None
    for part in _eligible_body_parts(msg):
        if part.get_content_type() == "text/plain":
            return "text/plain", part.get_content()
        if html_part is None and part.get_content_type() == "text/html":
            html_part = part
    if html_part is not None:
        html = html_part.get_content()
        html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
        html = re.sub(r"(?i)</p\s*>|<br\s*/?>", "\n", html)
        return "text/html", re.sub(r"(?s)<[^>]+>", "", html)
    return "none", ""


def not_authored_spans(text: str) -> list[tuple[int, int]]:
    """Character spans that are certainly NOT the sender's own new prose."""
    spans: list[tuple[int, int]] = []
    pos = 0
    cut: int | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if cut is None and (_QUOTE_HEAD.match(stripped) or _SIG_SEP.match(stripped)
                            or _DISCLAIMER_RULE.match(stripped)):
            # Everything from here to the end is quote or boilerplate. In this
            # corpus a signature is never followed by more authored prose.
            cut = pos
        pos += len(line)
    if cut is not None:
        spans.append((cut, len(text)))

    # Angle-quoted runs above the cut (bottom-posting puts them first).
    pos, start = 0, None
    for line in text.splitlines(keepends=True):
        if _ANGLE_QUOTE.match(line):
            if start is None:
                start = pos
        elif start is not None:
            spans.append((start, pos))
            start = None
        pos += len(line)
    if start is not None:
        spans.append((start, len(text)))
    return _merge(spans)


def _merge(spans):
    if not spans:
        return []
    spans = sorted(spans)
    out = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(s) for s in out]


def intersects_quoted(text: str, start: int, end: int) -> bool:
    return any(start < qe and end > qs for qs, qe in not_authored_spans(text))


def authored_text(text: str) -> str:
    """The complement of not_authored_spans, concatenated."""
    bad = not_authored_spans(text)
    keep, pos = [], 0
    for qs, qe in bad:
        if pos < qs:
            keep.append(text[pos:qs])
        pos = max(pos, qe)
    if pos < len(text):
        keep.append(text[pos:])
    return "".join(keep).strip()


if __name__ == "__main__":
    import sys
    from pathlib import Path
    ref, body = text_part(Path(sys.argv[1]).read_bytes())
    print(f"--- part: {ref}")
    print(f"--- not authored: {not_authored_spans(body)}")
    print("--- authored text follows ---")
    print(authored_text(body))
