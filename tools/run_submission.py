#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from email import policy
from email.parser import BytesParser
from email.utils import parsedate_to_datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))

from authored_region import intersects_quoted, text_part  # noqa: E402
from audit_relationship_candidates import (  # noqa: E402
    audit_relationship_candidates,
    candidate_summary,
)
from compare_semantic_outputs import compare_dirs  # noqa: E402
from quality_diagnostics import (  # noqa: E402
    dyad_symmetrisation,
    party_diagnostics,
    subgroup_prediction_diagnostics,
    thread_diagnostics,
)
from score_public import jl, score_parties, score_tone  # noqa: E402
from submission.src.authored import CONFIDENCE_LEVELS  # noqa: E402
from temporal_diagnostics import temporal_trend_diagnostics  # noqa: E402
from validate_submission import build_truth  # noqa: E402

AXES = ("formality", "warmth", "directness", "urgency", "deference")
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
IDENTITY_FILES = (
    "party_assignments.jsonl",
    "canonical_parties.jsonl",
    "possible_same_party.jsonl",
    "message_participants.jsonl",
    "relationship_edges.jsonl",
)
TONE_KEY = re.compile(
    r"^(tone|formality|warmth|directness|urgency|deference|acts|"
    r"acts_distribution|sentiment)$",
    re.IGNORECASE,
)


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def rate(numerator: int, denominator: int):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else 0.0,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def walk_keys(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield key
            yield from walk_keys(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from walk_keys(value)


def normalized_peak_rss_bytes(raw: int) -> int:
    # ru_maxrss is bytes on macOS and KiB on Linux.
    return int(raw if platform.system() == "Darwin" else raw * 1024)


def total_memory_bytes():
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
        return int(page_size * pages)
    except (AttributeError, OSError, ValueError):
        return None


def machine_description():
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "total_memory_bytes": total_memory_bytes(),
    }


def run_pipeline(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "submission" / "src" / "pipeline.py"),
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(output_dir),
    ]
    t0 = time.perf_counter()
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    elapsed = time.perf_counter() - t0
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout + proc.stderr)
    return {
        "wall_seconds": elapsed,
        "peak_rss_bytes": normalized_peak_rss_bytes(max(before, after)),
        "stdout": proc.stdout,
    }


def load_ledger(input_dir: Path):
    rows = load_jsonl(input_dir / "source_ledger.jsonl")
    return {row["message_id"]: row for row in rows}


def load_message_dates(input_dir: Path):
    dates = {}
    for mid, row in load_ledger(input_dir).items():
        raw = (input_dir / row["eml_path"]).read_bytes()
        message = BytesParser(policy=policy.default).parsebytes(raw)
        try:
            value = parsedate_to_datetime(message.get("Date"))
            dates[mid] = value.isoformat() if value is not None else None
        except (TypeError, ValueError, OverflowError):
            dates[mid] = None
    return dates


def occurrence_scope_from_outputs(assignments, parties, ledger):
    party_by_id = {p["party_id"]: p for p in parties}
    scope = {}
    for row in assignments:
        mid = row["message_id"]
        lr = ledger[mid]
        scope[row["occurrence_id"]] = {
            "org_id": lr["org_id"],
            "workspace_id": lr["workspace_id"],
            "party_id": row["party_id"],
        }
    return scope, party_by_id


def coverage_diagnostics(
    *,
    input_dir: Path,
    assignments,
    parties,
    participants,
    tones,
    profiles,
    semantic_hash_agreement,
):
    ledger = load_ledger(input_dir)
    occurrence_scope, _ = occurrence_scope_from_outputs(assignments, parties, ledger)
    _truth_ledger, truth_occurrences, _truth_texts, _truth_from = build_truth(input_dir)

    assignment_counts = Counter(r["occurrence_id"] for r in assignments)
    truth_occurrence_ids = set(truth_occurrences)

    membership_counts = Counter()
    for party in parties:
        membership_counts.update(party.get("member_occurrence_ids") or [])

    message_ids = set(ledger)
    participant_counts = Counter(r["message_id"] for r in participants)
    tone_counts = Counter(r["message_id"] for r in tones)

    # Evidence-span validity.
    selected_text = {}
    for mid, lr in ledger.items():
        raw = (input_dir / lr["eml_path"]).read_bytes()
        ref, body = text_part(raw)
        selected_text[mid] = (ref, body)

    evidence_total = 0
    evidence_valid = 0
    for row in tones:
        expected_ref, body = selected_text.get(row["message_id"], ("none", ""))
        for ev in row.get("evidence") or []:
            evidence_total += 1
            start, end = ev.get("span_start"), ev.get("span_end")
            quote = ev.get("quote")
            ok = (
                isinstance(start, int)
                and isinstance(end, int)
                and 0 <= start < end <= len(body)
                and ev.get("part_ref") == expected_ref
                and body[start:end] == quote
                and not intersects_quoted(body, start, end)
            )
            evidence_valid += int(ok)

    # Exact ordered-dyad profile provenance.
    scored_by_dyad = defaultdict(set)
    for row in tones:
        if row.get("verdict") != "SCORED":
            continue
        for to_party_id in row.get("to_party_ids") or []:
            scored_by_dyad[
                (
                    row.get("org_id"),
                    row.get("workspace_id"),
                    row.get("from_party_id"),
                    to_party_id,
                )
            ].add(row["message_id"])

    profile_valid = 0
    for p in profiles:
        key = (
            p.get("org_id"),
            p.get("workspace_id"),
            p.get("from_party_id"),
            p.get("to_party_id"),
        )
        mids = list((p.get("provenance") or {}).get("message_ids") or [])
        allowed = scored_by_dyad.get(key, set())
        ok = (
            set(mids) == allowed
            and len(mids) == len(set(mids))
            and p.get("n_scored_messages") == len(mids)
            and (
                p.get("verdict") != "SCORED"
                or len(set(mids)) >= 3
            )
        )
        profile_valid += int(ok)

    # Scope validity on canonical parties.
    scope_violations = 0
    for party in parties:
        member_scopes = [
            occurrence_scope[oid]
            for oid in party.get("member_occurrence_ids") or []
            if oid in occurrence_scope
        ]
        orgs = {s["org_id"] for s in member_scopes}
        workspaces = {s["workspace_id"] for s in member_scopes}
        if orgs != {party.get("org_id")}:
            scope_violations += 1
        expected_ws = next(iter(workspaces)) if len(workspaces) == 1 else None
        if party.get("workspace_id") != expected_ws:
            scope_violations += 1

    # Tone keys in identity outputs are computed elsewhere and injected later.
    return {
        "occurrence_assignment": rate(
            sum(1 for oid in truth_occurrence_ids if assignment_counts[oid] == 1),
            len(truth_occurrence_ids),
        ),
        "party_membership": rate(
            sum(1 for oid in truth_occurrence_ids if membership_counts[oid] >= 1),
            len(truth_occurrence_ids),
        ),
        "membership_uniqueness": rate(
            sum(1 for oid in truth_occurrence_ids if membership_counts[oid] == 1),
            len(truth_occurrence_ids),
        ),
        "message_participation": rate(
            sum(1 for mid in message_ids if participant_counts[mid] == 1),
            len(message_ids),
        ),
        "tone_observation": rate(
            sum(1 for mid in message_ids if tone_counts[mid] == 1),
            len(message_ids),
        ),
        "evidence_span_validity": rate(evidence_valid, evidence_total),
        "profile_provenance_validity": rate(profile_valid, len(profiles)),
        "scope_violations": scope_violations,
        "deterministic_hash_agreement": semantic_hash_agreement,
    }


def tone_keys_in_identity_outputs(output_dir: Path):
    count = 0
    examples = []
    for name in IDENTITY_FILES:
        for row in load_jsonl(output_dir / name):
            leaked = sorted({k for k in walk_keys(row) if TONE_KEY.match(k)})
            if leaked:
                count += len(leaked)
                if len(examples) < 5:
                    examples.append({"file": name, "keys": leaked})
    return {"count": count, "examples": examples}


def risk_coverage_curve(tone_labels, tone_rows):
    obs = {r["message_id"]: r for r in tone_rows}
    eligible_total = 0
    grouped_errors = defaultdict(list)

    for truth in tone_labels:
        if truth.get("verdict") != "SCORED":
            continue

        axes = [
            ax
            for ax in AXES
            if ax not in (truth.get("masked_axes") or [])
            and (truth.get("tone") or {}).get(ax) is not None
        ]
        if not axes:
            continue

        eligible_total += 1
        pred = obs.get(truth["message_id"])
        if not pred or pred.get("verdict") != "SCORED" or not pred.get("tone"):
            continue
        confidence = pred.get("confidence")
        if not isinstance(confidence, (int, float)):
            continue

        errors = [
            abs(pred["tone"][ax] - truth["tone"][ax])
            for ax in axes
            if isinstance(pred["tone"].get(ax), int)
        ]
        if not errors:
            continue
        grouped_errors[float(confidence)].append(statistics.mean(errors))

    points = []
    cumulative_errors = []
    covered = 0
    previous_coverage = 0.0
    area = 0.0

    for confidence in sorted(grouped_errors, reverse=True):
        errors = grouped_errors[confidence]
        cumulative_errors.extend(errors)
        covered += len(errors)
        coverage = covered / eligible_total if eligible_total else 0.0
        risk = statistics.mean(cumulative_errors) if cumulative_errors else 0.0
        points.append(
            {
                "min_confidence": confidence,
                "covered": covered,
                "eligible": eligible_total,
                "coverage": round(coverage, 6),
                "risk_mean_absolute_error": round(risk, 6),
            }
        )
        area += risk * (coverage - previous_coverage)
        previous_coverage = coverage

    return {
        "points": points,
        "area_under_risk_coverage_curve": round(area, 6),
        "max_observed_coverage": round(previous_coverage, 6),
        "unique_confidence_levels": len(grouped_errors),
        "risk_definition": (
            "mean per-message absolute error across eligible unmasked tone axes"
        ),
        "note": (
            "Confidence is a coarse heuristic, not a calibrated probability; "
            "ties are aggregated at the same threshold."
        ),
    }


def confidence_ranking_diagnostics(
    *,
    input_dir: Path,
    tone_labels,
    tone_rows,
    authored_rows,
):
    """Summarise deterministic ordinal confidence without treating it as probability."""
    level_by_value = {value: name for name, value in CONFIDENCE_LEVELS.items()}
    obs = {row["message_id"]: row for row in tone_rows}
    support = Counter()
    by_language = defaultdict(Counter)
    errors = defaultdict(list)

    for row in tone_rows:
        if row.get("verdict") != "SCORED":
            continue
        level = level_by_value.get(row.get("confidence"), "UNKNOWN")
        support[level] += 1

    for truth in tone_labels:
        pred = obs.get(truth["message_id"])
        if not pred or pred.get("verdict") != "SCORED":
            continue
        level = level_by_value.get(pred.get("confidence"), "UNKNOWN")
        language = str(truth.get("language") or "UNKNOWN")
        by_language[language][level] += 1

        if truth.get("verdict") != "SCORED":
            continue
        axes = [
            axis
            for axis in AXES
            if axis not in (truth.get("masked_axes") or [])
            and (truth.get("tone") or {}).get(axis) is not None
            and isinstance((pred.get("tone") or {}).get(axis), int)
        ]
        if axes:
            errors[level].append(
                statistics.mean(
                    abs(pred["tone"][axis] - truth["tone"][axis])
                    for axis in axes
                )
            )

    ledger = load_ledger(input_dir)
    authored_by_mid = {row["message_id"]: row for row in authored_rows}
    lengths = defaultdict(list)
    for row in tone_rows:
        if row.get("verdict") != "SCORED":
            continue
        mid = row["message_id"]
        ledger_row = ledger.get(mid)
        authored_row = authored_by_mid.get(mid)
        if ledger_row is None or authored_row is None:
            continue
        _, body = text_part((input_dir / ledger_row["eml_path"]).read_bytes())
        authored = " ".join(
            body[span["span_start"]:span["span_end"]]
            for span in authored_row.get("authored_spans") or []
        )
        token_count = len(re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9'’]+", authored))
        level = level_by_value.get(row.get("confidence"), "UNKNOWN")
        lengths[level].append(token_count)

    ordered_levels = ["LOW", "MEDIUM", "HIGH"]
    return {
        "interpretation": "deterministic_ordinal_rank_not_probability",
        "levels": CONFIDENCE_LEVELS,
        "support_by_level": {
            level: support.get(level, 0) for level in ordered_levels
        },
        "risk_by_level": {
            level: {
                "reference_support": len(errors.get(level, [])),
                "mean_absolute_error": (
                    round(statistics.mean(errors[level]), 6)
                    if errors.get(level)
                    else None
                ),
            }
            for level in ordered_levels
        },
        "by_reference_language": {
            language: {
                level: counts.get(level, 0) for level in ordered_levels
            }
            for language, counts in sorted(by_language.items())
        },
        "authored_length_tokens_by_level": {
            level: {
                "support": len(lengths.get(level, [])),
                "mean": (
                    round(statistics.mean(lengths[level]), 3)
                    if lengths.get(level)
                    else None
                ),
                "median": (
                    statistics.median(lengths[level])
                    if lengths.get(level)
                    else None
                ),
            }
            for level in ordered_levels
        },
        "signals": [
            "prediction_specific_cues",
            "selected_evidence_is_cue_backed",
            "independent_aligned_targets",
            "explicit_act_alignment",
            "authored_text_sparsity",
        ],
    }


def score_tone_by_reference_language(tone_labels, output_dir: Path):
    grouped = defaultdict(list)
    for label in tone_labels:
        grouped[str(label.get("language") or "UNKNOWN")].append(label)

    return {
        language: score_tone(labels, output_dir)
        for language, labels in sorted(grouped.items())
    }


def public_evaluation(labels_dir: Path, output_dir: Path, tones, assignments, parties):
    tone_path = labels_dir / "public_tone_labels.jsonl"
    pair_path = labels_dir / "public_party_pairs.jsonl"
    if not tone_path.is_file() or not pair_path.is_file():
        return None

    tone_labels = jl(tone_path)
    pair_labels = jl(pair_path)
    overall_tone = score_tone(tone_labels, output_dir)
    overall_parties = score_parties(pair_labels, output_dir)

    tone_by_mid = {r["message_id"]: r for r in tones}

    per_language = score_tone_by_reference_language(tone_labels, output_dir)

    per_org_tone = {}
    orgs = sorted(
        {
            str(tone_by_mid[t["message_id"]].get("org_id") or "UNKNOWN")
            for t in tone_labels
            if t["message_id"] in tone_by_mid
        }
    )
    for org in orgs:
        subset = [
            t
            for t in tone_labels
            if t["message_id"] in tone_by_mid
            and str(tone_by_mid[t["message_id"]].get("org_id") or "UNKNOWN")
            == org
        ]
        per_org_tone[org] = score_tone(subset, output_dir)

    assignment_to_party = {r["occurrence_id"]: r["party_id"] for r in assignments}
    party_to_org = {p["party_id"]: p["org_id"] for p in parties}

    pair_by_org = defaultdict(list)
    for row in pair_labels:
        pid = assignment_to_party.get(row["left_occurrence_id"])
        org = party_to_org.get(pid, "UNKNOWN")
        pair_by_org[str(org)].append(row)

    per_org_parties = {
        org: score_parties(rows, output_dir)
        for org, rows in sorted(pair_by_org.items())
    }

    return {
        "party_metrics": overall_parties,
        "tone_metrics": overall_tone,
        "per_language_metrics": per_language,
        "per_organisation_metrics": {
            org: {
                "tone": per_org_tone.get(org),
                "parties": per_org_parties.get(org),
            }
            for org in sorted(set(per_org_tone) | set(per_org_parties))
        },
        "abstention_confusion_matrix": {
            "true_abstain": overall_tone["abstention"]["true_abstain"],
            "dodge": overall_tone["abstention"]["dodge"],
            "over_claim": overall_tone["abstention"]["over_claim"],
            "scorable_total": sum(
                1 for t in tone_labels if t.get("verdict") == "SCORED"
            ),
            "abstainable_total": sum(
                1
                for t in tone_labels
                if t.get("verdict") == "INSUFFICIENT_EVIDENCE"
            ),
        },
        "risk_coverage": risk_coverage_curve(tone_labels, tones),
    }


def verify_determinism(input_dir: Path, primary_output: Path):
    with tempfile.TemporaryDirectory(prefix="email_pipeline_determinism_") as tmp:
        second = Path(tmp)
        run_pipeline(input_dir, second)

        matches = 0
        mismatches = []
        for name in SEMANTIC_FILES:
            first_hash = sha256_file(primary_output / name)
            second_hash = sha256_file(second / name)
            if first_hash == second_hash:
                matches += 1
            else:
                mismatches.append(name)

    return {
        "numerator": matches,
        "denominator": len(SEMANTIC_FILES),
        "rate": matches / len(SEMANTIC_FILES),
        "mismatches": mismatches,
    }


def build_address_profiles_from_assignments(assignments, parties):
    # One item per distinct address surface, carrying the final party's org.
    party_by_id = {p["party_id"]: p for p in parties}
    seen = set()
    profiles = []
    for row in assignments:
        key = (row["party_id"], row["raw_address"])
        if key in seen:
            continue
        seen.add(key)
        party = party_by_id[row["party_id"]]
        profiles.append({"org_id": party["org_id"], "address": row["raw_address"]})
    return profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "input")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "submission" / "output",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=ROOT / "data" / "reference",
    )
    parser.add_argument(
        "--skip-determinism",
        action="store_true",
        help="Skip the second semantic-output run.",
    )
    parser.add_argument(
        "--baseline-output-dir",
        type=Path,
        help=(
            "Optional prior semantic-output directory to compare against the "
            "new run. Differences are diagnostic and do not fail the run."
        ),
    )
    args = parser.parse_args()

    if args.baseline_output_dir is not None and not args.baseline_output_dir.is_dir():
        parser.error(
            f"--baseline-output-dir is not a directory: {args.baseline_output_dir}"
        )

    primary = run_pipeline(args.input_dir, args.output_dir)

    assignments = load_jsonl(args.output_dir / "party_assignments.jsonl")
    parties = load_jsonl(args.output_dir / "canonical_parties.jsonl")
    possible_same = load_jsonl(args.output_dir / "possible_same_party.jsonl")
    participants = load_jsonl(args.output_dir / "message_participants.jsonl")
    tones = load_jsonl(args.output_dir / "tone_observations.jsonl")
    profiles = load_jsonl(args.output_dir / "relationship_tone_profiles.jsonl")
    edges = load_jsonl(args.output_dir / "relationship_edges.jsonl")
    authored_rows = load_jsonl(args.output_dir / "authored_region_report.jsonl")

    existing_path = args.output_dir / "quality_report.json"
    quality = json.loads(existing_path.read_text(encoding="utf-8"))

    deterministic = (
        {
            "numerator": 0,
            "denominator": 0,
            "rate": 0.0,
            "mismatches": [],
            "skipped": True,
        }
        if args.skip_determinism
        else verify_determinism(args.input_dir, args.output_dir)
    )
    if deterministic["mismatches"]:
        parser.error(
            "semantic determinism check failed for: "
            + ", ".join(deterministic["mismatches"])
        )

    coverage = coverage_diagnostics(
        input_dir=args.input_dir,
        assignments=assignments,
        parties=parties,
        participants=participants,
        tones=tones,
        profiles=profiles,
        semantic_hash_agreement=deterministic,
    )

    tone_key_diag = tone_keys_in_identity_outputs(args.output_dir)
    coverage["tone_keys_in_identity_outputs"] = tone_key_diag["count"]

    address_profiles = build_address_profiles_from_assignments(assignments, parties)
    party_diag = party_diagnostics(
        parties,
        possible_same,
        address_profiles,
    )
    thread_diag = thread_diagnostics(participants)

    scored = [r for r in tones if r.get("verdict") == "SCORED"]
    pred_dist = {}
    for ax in AXES:
        vals = [r["tone"][ax] for r in scored if r.get("tone")]
        pred_dist[ax] = {
            "n": len(vals),
            "sd": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "hist": {str(i): vals.count(i) for i in range(1, 6)},
        }

    quality["coverage"] = coverage
    quality["party_diagnostics"] = party_diag
    quality["thread_diagnostics"] = thread_diag
    quality["distributions"] = {
        "tone_axes": pred_dist,
        "party": {
            "addresses_per_party": party_diag["addresses_per_party"],
            "occurrences_per_party": party_diag["occurrences_per_party"],
        },
    }
    quality["prediction_breakdown"] = {
        "by_language": subgroup_prediction_diagnostics(tones, "language"),
        "by_organisation": subgroup_prediction_diagnostics(tones, "org_id"),
    }
    quality["directionality"] = {
        "dyad_symmetrisation": dyad_symmetrisation(profiles),
    }
    quality["separation"]["tone_keys_in_identity_outputs"] = tone_key_diag
    quality["runtime"] = {
        "pipeline_wall_seconds": round(primary["wall_seconds"], 6),
        "peak_rss_bytes": primary["peak_rss_bytes"],
        "peak_memory_measurement": "resource.getrusage(RUSAGE_CHILDREN).ru_maxrss",
        "machine": machine_description(),
    }
    quality["determinism"] = deterministic
    quality["invariant_violations_encountered"] = {
        "items": [],
        "note": (
            "No validator-invariant failure was recorded after the first "
            "validated vertical slice. Intentionally corrupted regression "
            "fixtures are not counted as development incidents."
        ),
    }
    quality["external_dependencies"] = {
        "used": False,
        "failure_behavior": "not_applicable_no_remote_or_paid_runtime_dependency",
    }

    public = public_evaluation(
        args.labels_dir,
        args.output_dir,
        tones,
        assignments,
        parties,
    )
    if public is not None:
        quality["party_metrics"] = public["party_metrics"]
        quality["tone_metrics"] = public["tone_metrics"]
        quality["evaluation_breakdown"] = {
            "basis": "public_reference_labels",
            "per_language": public["per_language_metrics"],
            "per_organisation": public["per_organisation_metrics"],
        }
        quality["abstention"]["confusion_matrix"] = public[
            "abstention_confusion_matrix"
        ]
        quality["risk_coverage"] = public["risk_coverage"]
        tone_labels = jl(args.labels_dir / "public_tone_labels.jsonl")
    else:
        quality["evaluation_breakdown"] = {
            "basis": "labels_unavailable",
            "per_language": {},
            "per_organisation": {},
        }
        quality["risk_coverage"] = {
            "points": [],
            "area_under_risk_coverage_curve": None,
            "note": "Reference labels unavailable; empirical risk cannot be computed.",
        }
        tone_labels = []

    quality["confidence_ranking"] = confidence_ranking_diagnostics(
        input_dir=args.input_dir,
        tone_labels=tone_labels,
        tone_rows=tones,
        authored_rows=authored_rows,
    )
    quality["temporal_trend_diagnostics"] = temporal_trend_diagnostics(
        profiles,
        tones,
        load_message_dates(args.input_dir),
    )
    relationship_candidates = audit_relationship_candidates(
        args.input_dir,
        args.output_dir,
    )
    quality["relationship_edge_audit"] = candidate_summary(
        relationship_candidates,
        len(edges),
    )

    # Recompute hashes for semantic artifacts after the primary run.
    quality["output_hashes"] = {
        name: sha256_file(args.output_dir / name)
        for name in SEMANTIC_FILES
    }
    if args.baseline_output_dir is not None:
        quality["semantic_diff"] = compare_dirs(
            args.baseline_output_dir,
            args.output_dir,
            max_records=20,
        )

    existing_path.write_text(
        json.dumps(quality, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(args.output_dir),
                "deterministic_hash_agreement": deterministic["rate"],
                "peak_rss_bytes": primary["peak_rss_bytes"],
                "public_evaluation_included": public is not None,
                "risk_coverage_points": (
                    len(public["risk_coverage"]["points"])
                    if public is not None
                    else 0
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
