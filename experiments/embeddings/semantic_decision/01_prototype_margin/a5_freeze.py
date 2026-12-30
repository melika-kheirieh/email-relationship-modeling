"""Frozen A5 confirmation constants and family-level helpers.

Standard library only. This module does not encode, train, or tune. It records
the A4 challenger freeze and aggregates already-produced predictions by
independent scenario family.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:  # pragma: no cover
    from .embedding_core import DATA_DIR, manifest_rows_from_jsonl, sha256_bytes
except ImportError:  # pragma: no cover
    from embedding_core import DATA_DIR, manifest_rows_from_jsonl, sha256_bytes


FROZEN_THRESHOLD = 0.04
FROZEN_MODEL_ID = "intfloat/multilingual-e5-small"
FROZEN_MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FROZEN_PREFIX = "query: "
FROZEN_BANK_FINGERPRINT = "9cdd09f5a24193791a765365a63d77939245fdcba5b05e6e5d713ab48fc3e8d1"
FROZEN_FINAL_SHA256 = "413d134fa0770f37b39c4b0d14bb6521edb468831b3fc518a52991d1de22b7ae"
FROZEN_PROTOTYPE_SHA256 = "e0bed4261124319a59ef3554d3e9a65bf0fe404e3ca12f45485c7db25c4a8c8e"
FROZEN_DEVELOPMENT_SHA256 = "ab2213fb45ebecd734112d016a356254f9335a8e6cb328d409630116a1d003c4"
FROZEN_SCORING_SHA256 = "c3f1a1238c6007d928dca974d6a7aec7d788b4d1e4ee0ba6dbf7543271291774"
HYBRID_IMPLEMENTED = False
HYBRID_DECISION = "NO HYBRID — insufficient development evidence"
EXPECTED_FINAL_ROWS = 57
EXPECTED_FINAL_FAMILIES = 19
LANGUAGES = ("en", "fr", "nl")

# FYI fired on every development row. A family whose only recovered expected
# act is FYI is not counted as an independent semantic win if FYI is also
# predicted on this fraction of families.
FYI_UBIQUITY_FLOOR = 0.80


def verify_sha256(path: Path, expected: str, *, label: str) -> str:
    actual = sha256_bytes(path.read_bytes())
    if actual != expected:
        raise RuntimeError(f"{label} hash mismatch: expected {expected}, got {actual}")
    return actual


def verify_frozen_inputs(data_dir: Path = DATA_DIR, experiment_dir: Path | None = None) -> dict[str, str]:
    """Confirm A4 inputs and scoring code have not moved since the freeze."""
    experiment_dir = experiment_dir or data_dir.parent
    return {
        "prototype.jsonl": verify_sha256(data_dir / "prototype.jsonl", FROZEN_PROTOTYPE_SHA256, label="prototype"),
        "development.jsonl": verify_sha256(
            data_dir / "development.jsonl", FROZEN_DEVELOPMENT_SHA256, label="development"
        ),
        "final_diagnostic.jsonl": verify_sha256(
            data_dir / "final_diagnostic.jsonl", FROZEN_FINAL_SHA256, label="final diagnostic"
        ),
        "semantic_challenger.py": verify_sha256(
            experiment_dir / "semantic_challenger.py",
            FROZEN_SCORING_SHA256,
            label="scoring implementation",
        ),
    }


def load_final_diagnostic_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Load the confirmation set only after verifying the freeze hash."""
    verify_sha256(data_dir / "final_diagnostic.jsonl", FROZEN_FINAL_SHA256, label="final diagnostic")
    rows = manifest_rows_from_jsonl(data_dir / "final_diagnostic.jsonl")
    if any(row.get("data_role") != "final_diagnostic" for row in rows):
        raise RuntimeError("final diagnostic file contains a non-confirmation role")
    if any(not str(row["scenario_family_id"]).startswith("FD") for row in rows):
        raise RuntimeError("final diagnostic family ids must use the FD prefix")
    families = {row["scenario_family_id"] for row in rows}
    if len(rows) != EXPECTED_FINAL_ROWS or len(families) != EXPECTED_FINAL_FAMILIES:
        raise RuntimeError(
            f"final diagnostic shape changed: {len(rows)} rows / {len(families)} families"
        )
    return rows


def classify_family(members: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarise one independent scenario family. Translations are not extra evidence."""
    by_language = {row["language"]: row for row in members}
    representative = by_language.get("en") or members[0]
    expected = list(representative.get("expected_acts", []))
    forbidden = list(representative.get("forbidden_acts", []))
    verdict = representative.get("expected_verdict")
    polarity = representative.get("act_polarity")
    predicted_by_language = {
        language: list(row.get("predicted_acts", [])) for language, row in sorted(by_language.items())
    }
    forbidden_fired = {
        language: sorted(set(predicted_by_language[language]) & set(forbidden))
        for language in predicted_by_language
    }
    expected_missed = {
        language: sorted(set(expected) - set(predicted_by_language[language]))
        for language in predicted_by_language
    }
    expected_hit = {
        language: sorted(set(expected) & set(predicted_by_language[language]))
        for language in predicted_by_language
    }
    consistent = len({tuple(preds) for preds in predicted_by_language.values()}) == 1
    any_forbidden = any(forbidden_fired.values())
    all_recovered = bool(expected) and all(not expected_missed[language] for language in predicted_by_language)
    any_recovered = bool(expected) and any(expected_hit[language] for language in predicted_by_language)
    any_predicted = any(predicted_by_language[language] for language in predicted_by_language)
    fyi_all = all("FYI" in predicted_by_language[language] for language in predicted_by_language)

    tags: list[str] = []
    if any_forbidden:
        tags.append("over_predicted")
    if verdict == "INSUFFICIENT_EVIDENCE":
        tags.append("insufficiency_overclaim" if any_predicted else "insufficiency_respected")
    elif expected:
        if all_recovered:
            tags.append("expected_recovered")
        elif any_recovered:
            tags.append("partially_correct")
        else:
            tags.append("failed")
    elif any_predicted:
        tags.append("unscored_extra")
    else:
        tags.append("control_clean")
    if not consistent:
        tags.append("cross_language_inconsistent")
    if fyi_all:
        tags.append("fyi_predicted")

    if "over_predicted" in tags or "insufficiency_overclaim" in tags:
        primary = "over_predicted"
    elif "failed" in tags:
        primary = "failed"
    elif "partially_correct" in tags:
        primary = "partially_correct"
    elif "expected_recovered" in tags:
        primary = "useful_candidate"
    elif "control_clean" in tags:
        primary = "control_clean"
    elif "unscored_extra" in tags:
        primary = "over_predicted"
    else:
        primary = "failed"

    return {
        "scenario_family_id": representative["scenario_family_id"],
        "examples": len(members),
        "languages": sorted(by_language),
        "expected_verdict": verdict,
        "act_polarity": polarity,
        "expected_acts": expected,
        "forbidden_acts": forbidden,
        "by_language": predicted_by_language,
        "forbidden_fired": forbidden_fired,
        "expected_missed": expected_missed,
        "expected_hit": expected_hit,
        "cross_language_consistent": consistent,
        "fyi_on_every_language": fyi_all,
        "tags": tags,
        "primary_status": primary,
    }


def family_summaries(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["scenario_family_id"]].append(record)
    return [classify_family(grouped[family]) for family in sorted(grouped)]


def mark_genuine_useful(summaries: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Independent families with a non-FYI-default recovery and no forbidden fire."""
    fyi_families = sum(1 for item in summaries if item.get("fyi_on_every_language"))
    fyi_rate = fyi_families / len(summaries) if summaries else 0.0
    fyi_is_default = fyi_rate >= FYI_UBIQUITY_FLOOR
    marked: list[dict[str, Any]] = []
    for item in summaries:
        recovered = set(act for hits in item["expected_hit"].values() for act in hits)
        all_recovered = item["primary_status"] == "useful_candidate"
        non_fyi_recovery = bool(recovered - {"FYI"})
        genuine = (
            all_recovered
            and not any(item["forbidden_fired"].values())
            and item["cross_language_consistent"]
            and (non_fyi_recovery or (not fyi_is_default and recovered == {"FYI"}))
        )
        marked.append(
            {
                **item,
                "genuine_useful_recovery": genuine,
                "fyi_family_rate": fyi_rate,
                "fyi_treated_as_default": fyi_is_default,
            }
        )
    return marked
