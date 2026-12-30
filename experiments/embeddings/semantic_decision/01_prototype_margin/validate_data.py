#!/usr/bin/env python3
"""Validate the embedding-v1 experiment data manifests and print a support report.

Standard library only. Imports nothing from the production pipeline, runs no
model, and makes no network call. Exits non-zero if any hard finding is raised.

    python3 experiments/embedding/v1/validate_data.py
    python3 experiments/embedding/v1/validate_data.py --report /tmp/support.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(__file__).resolve().parent / "data"
FAMILIES_FILE = DATA_DIR / "scenario_families.json"
SEAL_FILE = DATA_DIR / "FINAL_DIAGNOSTIC_SHA256.txt"

ROLE_FILES = {
    "prototype": "prototype.jsonl",
    "development": "development.jsonl",
    "final_diagnostic": "final_diagnostic.jsonl",
}

ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
LANGUAGES = ("en", "fr", "nl")
VERDICTS = ("SCORED", "INSUFFICIENT_EVIDENCE")
POLARITIES = ("positive", "near_negative", "control")
CONFIDENCES = ("high", "medium")

REQUIRED_FIELDS = (
    "example_id",
    "scenario_family_id",
    "data_role",
    "language",
    "is_translation_of",
    "translation_reviewed",
    "synthetic",
    "text",
    "expected_verdict",
    "expected_acts",
    "forbidden_acts",
    "expected_tone",
    "act_polarity",
    "multi_label",
    "label_confidence",
    "label_rationale",
    "provenance",
)

# Coverage the final diagnostic is required to exercise, per the A2 contract.
REQUIRED_FINAL_COVERAGE = (
    "explicit_request",
    "indirect_request",
    "conditional_or_bounded_approval",
    "fyi_status_without_request",
    "apology_versus_sympathy",
    "complaint_without_escalation",
    "escalation_versus_ordinary_complaint",
    "multi_act",
    "short_neutral_content",
    "genuine_insufficient_evidence",
    "automated_message_control",
    "calm_reply_above_emotional_quote",
)

# Surface forms asserted in tests/test_tone.py, experiments/llm_shadow/dev_cases.jsonl
# or the lockbox module, and therefore already encoded in the deterministic cue set.
# Presence in the final diagnostic is a warning, not proof of leakage: this is a
# tripwire against accidentally cloning rule wording, not a novelty proof.
RULE_ENCODED_SURFACES = (
    "no rush",
    "geen haast",
    "aucune urgence",
    "geen enkele urgentie",
    "take your time",
    "nothing turns on it",
    "for your information",
    "pour information",
    "ter info",
    "i apologise",
    "apologies for",
    "het spijt me",
    "akkoord van mijn kant",
    "unacceptable",
    "inadmissible",
    "onaanvaardbaar",
    "third request",
    "fourth time",
    "fifth time",
    "quatrieme fois",
    "vierde keer",
    "congratulations",
    "van harte gefeliciteerd",
    "drinks after the closing",
    "i was wondering whether",
    "je me demandais si",
    "ik vroeg me af of",
    "s'il vous plait",
    "alstublieft",
)


def normalise(text: str) -> str:
    """Case-folded, accent-stripped, whitespace-collapsed form for comparisons."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.lower().split())


def load_rows(path: Path, findings: list[str]) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        findings.append(f"missing manifest: {path.relative_to(ROOT)}")
        return rows
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            findings.append(f"{path.name}:{lineno}: invalid JSON ({exc.msg})")
    return rows


def check_row(row: dict, role: str, findings: list[str]) -> None:
    example_id = row.get("example_id", "<missing example_id>")
    where = f"{role}/{example_id}"

    for field in REQUIRED_FIELDS:
        if field not in row:
            findings.append(f"{where}: missing required field '{field}'")
    if any(field not in row for field in REQUIRED_FIELDS):
        return

    if row["data_role"] != role:
        findings.append(
            f"{where}: data_role '{row['data_role']}' does not match its file role '{role}'"
        )
    if row["language"] not in LANGUAGES:
        findings.append(f"{where}: invalid language '{row['language']}'")
    if row["expected_verdict"] not in VERDICTS:
        findings.append(f"{where}: invalid expected_verdict '{row['expected_verdict']}'")
    if row["act_polarity"] not in POLARITIES:
        findings.append(f"{where}: invalid act_polarity '{row['act_polarity']}'")
    if row["label_confidence"] not in CONFIDENCES:
        findings.append(f"{where}: invalid label_confidence '{row['label_confidence']}'")

    for field in ("expected_acts", "forbidden_acts"):
        value = row[field]
        if not isinstance(value, list):
            findings.append(f"{where}: {field} must be a list")
            continue
        for act in value:
            if act not in ACTS:
                findings.append(f"{where}: invalid act '{act}' in {field}")
        if len(set(value)) != len(value):
            findings.append(f"{where}: duplicate entries in {field}")

    if isinstance(row["expected_acts"], list) and isinstance(row["forbidden_acts"], list):
        overlap = sorted(set(row["expected_acts"]) & set(row["forbidden_acts"]))
        if overlap:
            findings.append(
                f"{where}: acts appear in both expected and forbidden: {', '.join(overlap)}"
            )

    if row["expected_verdict"] == "INSUFFICIENT_EVIDENCE" and row["expected_acts"]:
        findings.append(
            f"{where}: abstention rows must carry no expected acts, found "
            f"{row['expected_acts']}"
        )

    if row["expected_tone"] is not None:
        findings.append(
            f"{where}: expected_tone must be null in A2; tone is a Track A control and "
            "was deliberately not labelled"
        )

    declared_multi = bool(row["multi_label"])
    actual_multi = isinstance(row["expected_acts"], list) and len(row["expected_acts"]) > 1
    if declared_multi != actual_multi:
        findings.append(
            f"{where}: multi_label is {declared_multi} but expected_acts has "
            f"{len(row['expected_acts'])} entries"
        )

    if not str(row["label_rationale"]).strip():
        findings.append(f"{where}: label_rationale is empty")
    if not isinstance(row["provenance"], dict) or not row["provenance"].get("rubric_ref"):
        findings.append(f"{where}: provenance must record a rubric_ref")

    if row["is_translation_of"] is None:
        if row["translation_reviewed"] is not None:
            findings.append(
                f"{where}: translation_reviewed must be null for a non-translation row"
            )
    elif not isinstance(row["translation_reviewed"], bool):
        findings.append(
            f"{where}: translation rows must record translation_reviewed as a boolean"
        )


def build_report() -> dict:
    """Validate every manifest and return the findings plus the support report."""
    findings: list[str] = []
    warnings: list[str] = []

    if not FAMILIES_FILE.is_file():
        return {
            "status": "FAIL",
            "finding_count": 1,
            "findings": [f"missing {FAMILIES_FILE.name}"],
            "warning_count": 0,
            "warnings": [],
        }
    registry = json.loads(FAMILIES_FILE.read_text(encoding="utf-8"))
    registered = {entry["family_id"]: entry for entry in registry["new_families"]}

    rows_by_role: dict[str, list[dict]] = {}
    for role, filename in ROLE_FILES.items():
        rows_by_role[role] = load_rows(DATA_DIR / filename, findings)
        for row in rows_by_role[role]:
            check_row(row, role, findings)

    all_rows = [row for rows in rows_by_role.values() for row in rows]

    # Unique example identifiers across every role.
    id_counts = Counter(row.get("example_id") for row in all_rows)
    for example_id, count in sorted(id_counts.items()):
        if count > 1:
            findings.append(f"example_id '{example_id}' appears {count} times")

    # A scenario family belongs to exactly one data role.
    family_roles: dict[str, set[str]] = defaultdict(set)
    for row in all_rows:
        family_roles[row.get("scenario_family_id")].add(row.get("data_role"))
    for family, roles in sorted(family_roles.items()):
        if len(roles) > 1:
            findings.append(
                f"scenario family '{family}' crosses data roles: {', '.join(sorted(roles))}"
            )

    # Registry agreement in both directions.
    for family, roles in sorted(family_roles.items()):
        if family not in registered:
            findings.append(f"scenario family '{family}' is not in scenario_families.json")
        elif registered[family]["role"] not in roles:
            findings.append(
                f"scenario family '{family}' is registered as "
                f"'{registered[family]['role']}' but its rows are {sorted(roles)}"
            )
    for family in sorted(registered):
        if family not in family_roles:
            findings.append(f"registered family '{family}' has no rows in any manifest")

    # Translation references must stay inside their own family.
    rows_by_id = {row.get("example_id"): row for row in all_rows}
    for row in all_rows:
        parent_id = row.get("is_translation_of")
        if parent_id is None:
            continue
        parent = rows_by_id.get(parent_id)
        if parent is None:
            findings.append(
                f"{row.get('example_id')}: is_translation_of '{parent_id}' does not exist"
            )
        elif parent.get("scenario_family_id") != row.get("scenario_family_id"):
            findings.append(
                f"{row.get('example_id')}: translation parent '{parent_id}' is in a "
                "different scenario family, which would split a family across roots"
            )

    # No shared text across roles, which would be copy-level leakage.
    text_roles: dict[str, set[str]] = defaultdict(set)
    for row in all_rows:
        text_roles[normalise(row.get("text", ""))].add(row.get("data_role"))
    for text, roles in text_roles.items():
        if len(roles) > 1:
            findings.append(
                f"identical text shared across roles {sorted(roles)}: {text[:60]!r}"
            )

    # Every final-diagnostic row carries an authored expectation.
    final_rows = rows_by_role.get("final_diagnostic", [])
    for row in final_rows:
        if "expected_verdict" not in row or "expected_acts" not in row:
            findings.append(
                f"final_diagnostic/{row.get('example_id')}: expected labels are missing"
            )

    # The final diagnostic must not share a family with the fit or development roles.
    fit_dev_families = {
        row.get("scenario_family_id")
        for role in ("prototype", "development")
        for row in rows_by_role.get(role, [])
    }
    final_families = {row.get("scenario_family_id") for row in final_rows}
    shared = sorted(fit_dev_families & final_families)
    if shared:
        findings.append(
            "final diagnostic shares scenario families with prototype/development: "
            + ", ".join(shared)
        )

    # All seven acts must appear somewhere in the experiment data.
    acts_present = {act for row in all_rows for act in row.get("expected_acts", [])}
    missing_acts = sorted(set(ACTS) - acts_present)
    if missing_acts:
        findings.append(
            "acts absent from every expected_acts list: " + ", ".join(missing_acts)
        )

    # Required final-diagnostic coverage, read from the registry tags.
    final_tags = {
        tag
        for family in final_families
        if family in registered
        for tag in registered[family].get("coverage_tags", [])
    }
    missing_coverage = [tag for tag in REQUIRED_FINAL_COVERAGE if tag not in final_tags]
    if missing_coverage:
        findings.append(
            "final diagnostic is missing required coverage: " + ", ".join(missing_coverage)
        )

    # Warning-level tripwire against cloning rule-encoded wording into the final set.
    for row in final_rows:
        haystack = normalise(row.get("text", ""))
        for surface in RULE_ENCODED_SURFACES:
            if normalise(surface) in haystack:
                warnings.append(
                    f"final_diagnostic/{row.get('example_id')}: contains rule-encoded "
                    f"surface {surface!r}; confirm this is intentional"
                )

    # Freeze verification, once the seal exists.
    final_path = DATA_DIR / ROLE_FILES["final_diagnostic"]
    final_digest = (
        hashlib.sha256(final_path.read_bytes()).hexdigest() if final_path.is_file() else None
    )
    seal_state = "absent"
    if SEAL_FILE.is_file() and final_digest:
        sealed = {}
        for line in SEAL_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.lstrip().startswith("#"):
                digest, _, name = line.partition("  ")
                sealed[name.strip()] = digest.strip()
        expected = sealed.get("experiments/embeddings/semantic_decision/01_prototype_margin/data/final_diagnostic.jsonl")
        if expected is None:
            findings.append("FINAL_DIAGNOSTIC_SHA256.txt does not cover final_diagnostic.jsonl")
            seal_state = "incomplete"
        elif expected != final_digest:
            findings.append(
                "final_diagnostic.jsonl no longer matches its recorded freeze hash; "
                "the frozen set must not be modified"
            )
            seal_state = "broken"
        else:
            seal_state = "verified"

    # ---- support report ----
    def support_for(rows: list[dict]) -> dict:
        act_positive = Counter()
        act_forbidden = Counter()
        for row in rows:
            act_positive.update(row.get("expected_acts", []))
            act_forbidden.update(row.get("forbidden_acts", []))
        return {
            "examples": len(rows),
            "scenario_families": len({row.get("scenario_family_id") for row in rows}),
            "by_language": dict(sorted(Counter(r.get("language") for r in rows).items())),
            "by_verdict": dict(sorted(Counter(r.get("expected_verdict") for r in rows).items())),
            "by_polarity": dict(sorted(Counter(r.get("act_polarity") for r in rows).items())),
            "by_label_confidence": dict(
                sorted(Counter(r.get("label_confidence") for r in rows).items())
            ),
            "multi_label_examples": sum(1 for r in rows if r.get("multi_label")),
            "synthetic_examples": sum(1 for r in rows if r.get("synthetic")),
            "non_synthetic_examples": sum(1 for r in rows if not r.get("synthetic")),
            "translation_rows": sum(1 for r in rows if r.get("is_translation_of")),
            "reviewed_translation_rows": sum(
                1 for r in rows if r.get("is_translation_of") and r.get("translation_reviewed")
            ),
            "act_positive_support": {act: act_positive.get(act, 0) for act in ACTS},
            "act_forbidden_support": {act: act_forbidden.get(act, 0) for act in ACTS},
            "examples_with_no_expected_act": sum(
                1 for r in rows if not r.get("expected_acts")
            ),
        }

    per_family = {}
    for row in all_rows:
        family = row.get("scenario_family_id")
        entry = per_family.setdefault(
            family,
            {
                "role": row.get("data_role"),
                "examples": 0,
                "languages": [],
                "expected_acts_union": set(),
                "polarity": row.get("act_polarity"),
            },
        )
        entry["examples"] += 1
        entry["languages"].append(row.get("language"))
        entry["expected_acts_union"].update(row.get("expected_acts", []))
    for entry in per_family.values():
        entry["languages"] = sorted(set(entry["languages"]))
        entry["expected_acts_union"] = sorted(entry["expected_acts_union"])

    # Sparsity is measured in independent scenario families, not in texts. The three
    # language variants of one family are translations of a single scenario root and
    # are not independent evidence.
    sparse = []
    for role, rows in rows_by_role.items():
        families_per_act: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            for act in row.get("expected_acts", []):
                families_per_act[act].add(row.get("scenario_family_id"))
        for act in ACTS:
            n_families = len(families_per_act.get(act, set()))
            if n_families == 0:
                sparse.append(f"{role}: {act} has no positive support")
            elif n_families < 2:
                sparse.append(
                    f"{role}: {act} positive support rests on {n_families} independent "
                    "scenario family, so it cannot carry a per-act conclusion alone"
                )
    for role, rows in rows_by_role.items():
        families_per_language: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            families_per_language[row.get("language")].add(row.get("scenario_family_id"))
        for language in LANGUAGES:
            n_families = len(families_per_language.get(language, set()))
            if n_families < 5:
                sparse.append(
                    f"{role}: {language} covers only {n_families} independent scenario "
                    "families"
                )

    report = {
        "experiment_id": registry["experiment_id"],
        "block": registry["block"],
        "baseline_commit": registry["baseline_commit"],
        "status": "PASS" if not findings else "FAIL",
        "finding_count": len(findings),
        "findings": findings,
        "warning_count": len(warnings),
        "warnings": warnings,
        "final_diagnostic_sha256": final_digest,
        "final_diagnostic_seal": seal_state,
        "totals": {
            "examples": len(all_rows),
            "scenario_families": len(family_roles),
            "acts_covered": sorted(acts_present),
        },
        "by_role": {role: support_for(rows) for role, rows in rows_by_role.items()},
        "by_family": dict(sorted(per_family.items())),
        "sparse_support_flags": sparse,
        "sparse_support_note": (
            "Sparse flags are disclosure, not a blocking condition. Any act or language "
            "flagged here cannot carry a generalisation claim on its own; report "
            "denominators alongside every subgroup result."
        ),
    }

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="write the support report as JSON")
    args = parser.parse_args()

    report = build_report()
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=False)
    print(rendered)
    if args.report:
        args.report.write_text(rendered + "\n", encoding="utf-8")

    return 1 if report["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
