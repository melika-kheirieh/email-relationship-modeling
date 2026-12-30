from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable

try:
    from .source_text import not_authored_spans as floor_not_authored_spans
except ImportError:
    from source_text import not_authored_spans as floor_not_authored_spans


_MOBILE_SIGNOFF = re.compile(
    r"^\s*(?:"
    r"sent from my (?:iphone|ipad|mobile|phone)"
    r"|envoy[ée] de mon (?:iphone|ipad|mobile|t[ée]l[ée]phone)"
    r"|verzonden vanaf mijn (?:iphone|ipad|mobiel|telefoon)"
    r")\s*[:.!)]*\s*$",
    re.IGNORECASE,
)

_DISCLAIMER_START = re.compile(
    r"^\s*(?:"
    r"this e-?mail and any attachment(?:s)? (?:are|is) confidential"
    r"|deze e-?mail en (?:eventuele )?bijlagen (?:zijn|is) vertrouwelijk"
    r"|ce courriel et (?:toute |ses )?pi[èe]ces? jointes? (?:sont|est) confidentiel"
    r"|ce message et (?:toute |ses )?pi[èe]ces? jointes? (?:sont|est) confidentiel"
    r")",
    re.IGNORECASE,
)

_SIGNOFF = re.compile(
    r"^\s*(?:"
    r"kind regards|best regards|regards|yours sincerely|yours faithfully"
    r"|met vriendelijke groet|vriendelijke groeten|hoogachtend"
    r"|cordialement|bien cordialement|sinc[èe]rement"
    r")\s*[,!.]?\s*$",
    re.IGNORECASE,
)

_NAME_LINE = re.compile(
    r"^[A-Za-zÀ-ÖØ-öø-ÿ'’.-]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ'’.-]+){1,4}$"
)

_GREETING_ONLY = re.compile(
    r"^\s*(?:hi|hello|hey|dear|bonjour|salut|beste|geachte)\b[^.!?]{0,80}[,!:]?\s*$",
    re.IGNORECASE,
)

# Evidence-only boilerplate filter. Keep this separate from _SIGNOFF so the
# authored-region boundary -- and therefore the text seen by the production
# tone scorers -- remains unchanged.
_EVIDENCE_SIGNOFF_ONLY = re.compile(
    r"^\s*(?:"
    r"kind regards|best regards|warm regards|regards|all the best"
    r"|yours sincerely|yours faithfully|sincerely|rgds|brgds"
    r"|met vriendelijke groet|vriendelijke groeten|hartelijke groeten|mvg"
    r"|cordialement|bien cordialement|sinc[èe]rement|bien à vous|bien a vous"
    r")\s*[,!.]?\s*$",
    re.IGNORECASE,
)

_SENTENCE_RE = re.compile(
    r"\S(?:.*?)(?:[.!?]+(?=\s|$)|(?=\n)|\Z)",
    re.DOTALL,
)

CONFIDENCE_LEVELS = {
    "LOW": 0.46,
    "MEDIUM": 0.58,
    "HIGH": 0.72,
}


@dataclass(frozen=True)
class EvidenceCue:
    """Internal, source-mapped explanation signal used only for evidence ranking."""

    family: str
    target: str
    strength: int
    start: int
    end: int


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    clean = sorted((a, b) for a, b in spans if a < b)
    if not clean:
        return []
    out = [list(clean[0])]
    for a, b in clean[1:]:
        if a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def _line_offsets(text: str):
    pos = 0
    for line in text.splitlines(keepends=True):
        start = pos
        pos += len(line)
        yield start, pos, line.rstrip("\r\n")


def _additional_boilerplate_spans(text: str) -> list[tuple[int, int]]:
    """Extra high-confidence boilerplate exclusions beyond the official floor."""
    rows = list(_line_offsets(text))
    spans: list[tuple[int, int]] = []

    for start, _, line in rows:
        if _MOBILE_SIGNOFF.match(line) or _DISCLAIMER_START.match(line):
            spans.append((start, len(text)))

    for i, (start, _, line) in enumerate(rows[:-1]):
        if not _SIGNOFF.match(line):
            continue

        j = i + 1
        while j < len(rows) and not rows[j][2].strip():
            j += 1
        if j >= len(rows):
            continue

        candidate = rows[j][2].strip()
        if _NAME_LINE.match(candidate) and "@" not in candidate and not any(ch.isdigit() for ch in candidate):
            spans.append((start, len(text)))

    return _merge_spans(spans)


def not_authored_spans(text: str) -> list[tuple[int, int]]:
    """Return conservative quoted/boilerplate spans for tone evidence."""
    return _merge_spans(
        list(floor_not_authored_spans(text)) + _additional_boilerplate_spans(text)
    )


def authored_spans(text: str) -> list[tuple[int, int]]:
    """Complement of conservative not-authored spans, preserving source offsets."""
    bad = not_authored_spans(text)
    spans: list[tuple[int, int]] = []
    pos = 0
    for a, b in bad:
        if pos < a:
            spans.append((pos, a))
        pos = max(pos, b)
    if pos < len(text):
        spans.append((pos, len(text)))
    return [(a, b) for a, b in spans if a < b]


def clean_authored(text: str, spans: list[tuple[int, int]]) -> str:
    return "\n".join(text[a:b] for a, b in spans).strip()


def evidence_span(
    text: str,
    spans: list[tuple[int, int]],
    max_chars: int = 320,
) -> tuple[int, int, str] | None:
    """Choose an exact substring from an authored source span."""
    for a, b in spans:
        segment = text[a:b]
        m = re.search(r"\S", segment)
        if not m:
            continue
        start = a + m.start()
        end = min(b, start + max_chars)
        quote = text[start:end].rstrip()
        end = start + len(quote)
        if end > start:
            return start, end, text[start:end]
    return None


def _source_sentences(
    text: str,
    spans: list[tuple[int, int]],
    max_chars: int = 320,
) -> list[tuple[int, int, str]]:
    """Return readable sentence/line candidates that never cross source spans."""
    candidates: list[tuple[int, int, str]] = []
    for a, b in spans:
        segment = text[a:b]
        for match in _SENTENCE_RE.finditer(segment):
            raw_start, raw_end = match.span()
            chunk = match.group(0)
            left_trim = len(chunk) - len(chunk.lstrip())
            right = chunk.rstrip()
            if not right:
                continue
            start = a + raw_start + left_trim
            end = a + raw_start + len(right)
            if end - start > max_chars:
                end = start + max_chars
                trimmed = text[start:end].rstrip()
                end = start + len(trimmed)
            if end > start:
                quote = text[start:end]
                # Greetings and conventional closings are structural styling,
                # not prediction-specific evidence. Excluding them here keeps
                # them out of both cue ranking and neutral fallback selection.
                if _GREETING_ONLY.match(quote) or _EVIDENCE_SIGNOFF_ONLY.match(quote):
                    continue
                candidates.append((start, end, quote))
    return candidates


def prediction_cues(
    text: str,
    spans: list[tuple[int, int]],
    tone: dict[str, int],
    acts: list[str],
    *,
    score_urgency: Callable[[str], int],
    score_warmth: Callable[[str], int],
    score_directness: Callable[[str], int],
    score_acts: Callable[[str], list[str]],
    max_chars: int = 320,
) -> list[EvidenceCue]:
    """Capture source-mapped explanation cues by reusing the production scorers.

    This intentionally does not duplicate tone lexicons. A sentence becomes a
    cue only when the existing scorer assigns it the same non-default signal or
    communicative act that appears in the full-message prediction.
    """
    cues: list[EvidenceCue] = []
    wanted_acts = set(acts)
    defaults = {"urgency": 3, "warmth": 2, "directness": 3}

    for start, end, quote in _source_sentences(text, spans, max_chars=max_chars):
        sentence_acts = set(score_acts(quote))
        for act in sorted(wanted_acts & sentence_acts):
            cues.append(
                EvidenceCue(
                    family=act.lower(),
                    target=f"act:{act}",
                    strength=10,
                    start=start,
                    end=end,
                )
            )

        axis_values = {
            "urgency": score_urgency(quote),
            "warmth": score_warmth(quote),
            "directness": score_directness(quote),
        }
        for axis, sentence_value in axis_values.items():
            full_value = tone.get(axis)
            default = defaults[axis]
            if full_value == default or sentence_value != full_value:
                continue
            if axis == "urgency":
                family = "urgency_relief" if full_value < default else "time_pressure"
            elif axis == "warmth":
                family = "recipient_friction" if full_value < default else "recipient_warmth"
            else:
                family = "hedged_expression" if full_value < default else "direct_expression"
            cues.append(
                EvidenceCue(
                    family=family,
                    target=f"axis:{axis}",
                    strength=4 + abs(full_value - default),
                    start=start,
                    end=end,
                )
            )
    return cues


def confidence_rank(
    text: str,
    spans: list[tuple[int, int]],
    tone: dict[str, int],
    acts: list[str],
    selected_evidence: tuple[int, int, str],
    *,
    score_urgency: Callable[[str], int],
    score_warmth: Callable[[str], int],
    score_directness: Callable[[str], int],
    score_acts: Callable[[str], list[str]],
) -> float:
    """Return a deterministic ordinal evidence rank, not a probability.

    The three fixed levels use only existing prediction-specific cues and the
    amount of authored text. Sparse text and neutral evidence fallback remain
    low; cue-backed predictions are medium; multiple independently aligned
    targets with an explicit act cue are high.
    """
    cues = prediction_cues(
        text,
        spans,
        tone,
        acts,
        score_urgency=score_urgency,
        score_warmth=score_warmth,
        score_directness=score_directness,
        score_acts=score_acts,
    )
    authored = " ".join(text[start:end] for start, end in spans)
    word_count = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9'’]+", authored))
    selected_start, selected_end, _ = selected_evidence
    selected_cues = [
        cue
        for cue in cues
        if cue.start == selected_start and cue.end == selected_end
    ]

    if word_count < 4 or not selected_cues:
        return CONFIDENCE_LEVELS["LOW"]

    targets = {cue.target for cue in selected_cues}
    has_explicit_act = any(cue.target.startswith("act:") for cue in selected_cues)
    if word_count >= 6 and has_explicit_act and len(targets) >= 2:
        return CONFIDENCE_LEVELS["HIGH"]
    return CONFIDENCE_LEVELS["MEDIUM"]


def select_prediction_evidence(
    text: str,
    spans: list[tuple[int, int]],
    tone: dict[str, int],
    acts: list[str],
    *,
    score_urgency: Callable[[str], int],
    score_warmth: Callable[[str], int],
    score_directness: Callable[[str], int],
    score_acts: Callable[[str], list[str]],
    max_chars: int = 320,
) -> tuple[int, int, str] | None:
    """Select source-exact evidence tied to the actual production prediction."""
    candidates = _source_sentences(text, spans, max_chars=max_chars)
    if not candidates:
        return None

    cues = prediction_cues(
        text,
        spans,
        tone,
        acts,
        score_urgency=score_urgency,
        score_warmth=score_warmth,
        score_directness=score_directness,
        score_acts=score_acts,
        max_chars=max_chars,
    )
    if cues:
        grouped: dict[tuple[int, int], list[EvidenceCue]] = {}
        for cue in cues:
            grouped.setdefault((cue.start, cue.end), []).append(cue)

        scorer_by_axis = {
            "urgency": score_urgency,
            "warmth": score_warmth,
            "directness": score_directness,
        }
        defaults = {"urgency": 3, "warmth": 2, "directness": 3}

        def cue_rank(item: tuple[tuple[int, int], list[EvidenceCue]]):
            (start, end), sentence_cues = item
            quote = text[start:end]
            conflict_count = 0
            for axis, scorer in scorer_by_axis.items():
                full_value = tone.get(axis)
                default = defaults[axis]
                if full_value == default:
                    continue
                sentence_value = scorer(quote)
                if sentence_value != default and sentence_value != full_value:
                    conflict_count += 1
            axis_count = sum(c.target.startswith("axis:") for c in sentence_cues)
            act_count = sum(c.target.startswith("act:") for c in sentence_cues)
            total_strength = sum(c.strength for c in sentence_cues)
            # A sentence that actively contradicts a non-default final axis is
            # demoted. Otherwise explicit communicative acts outrank incidental
            # styling cues such as a courtesy phrase.
            return (-conflict_count, act_count, axis_count, total_strength, -(end - start), -start)

        (start, end), _ = max(grouped.items(), key=cue_rank)
        return start, end, text[start:end]

    # Honest fallback: prefer substantive authored prose without pretending it
    # is a causal cue. If all candidates are short/greeting-like, use the first.
    substantive = []
    for start, end, quote in candidates:
        words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9'’]+", quote)
        if len(words) >= 4 and not _GREETING_ONLY.match(quote):
            substantive.append((start, end, quote))
    if substantive:
        return substantive[0]
    return candidates[0]


def intersects_not_authored(text: str, start: int, end: int) -> bool:
    return any(start < b and end > a for a, b in not_authored_spans(text))
