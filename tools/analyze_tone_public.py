#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from authored_region import text_part  # noqa: E402
from submission.src.authored import authored_spans, clean_authored  # noqa: E402

AXES = ("formality", "warmth", "directness", "urgency", "deference")
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
DODGE_COST = 2.0


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def f1(precision: float, recall: float) -> float:
    return (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )


def normalize_for_fingerprint(text: str) -> str:
    """Normalize obvious surface variation without using public labels."""
    t = text.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " <url> ", t)
    t = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " <email> ", t)
    t = re.sub(r"\b\d+(?:[.,:/-]\d+)*\b", " <num> ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def short_text(text: str, limit: int = 240) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "Development-only diagnostics for public tone labels. "
            "This tool does not change runtime predictions."
        )
    )
    ap.add_argument("--input-dir", type=Path, default=ROOT / "data/input")
    ap.add_argument("--labels-dir", type=Path, default=ROOT / "data/reference")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "submission/output")
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=ROOT / "analysis/tone_public",
    )
    args = ap.parse_args()

    labels = {
        r["message_id"]: r
        for r in load_jsonl(args.labels_dir / "public_tone_labels.jsonl")
    }
    predictions = {
        r["message_id"]: r
        for r in load_jsonl(args.output_dir / "tone_observations.jsonl")
    }
    participants = {
        r["message_id"]: r
        for r in load_jsonl(args.output_dir / "message_participants.jsonl")
    }
    ledger = {
        r["message_id"]: r
        for r in load_jsonl(args.input_dir / "source_ledger.jsonl")
    }

    rows = []
    fingerprint_groups = defaultdict(list)
    thread_groups = defaultdict(list)

    for mid in sorted(labels):
        label = labels[mid]
        pred = predictions.get(mid)
        lr = ledger[mid]

        raw = (args.input_dir / lr["eml_path"]).read_bytes()
        _part_ref, body = text_part(raw)
        spans = authored_spans(body)
        authored = clean_authored(body, spans)

        normalized = normalize_for_fingerprint(authored)
        fingerprint = hashlib.sha256(
            normalized.encode("utf-8")
        ).hexdigest()[:16]

        thread_id = (participants.get(mid) or {}).get("thread_id")

        fingerprint_groups[fingerprint].append(mid)
        if thread_id:
            thread_groups[thread_id].append(mid)

        label_verdict = label["verdict"]
        pred_verdict = pred.get("verdict") if pred else "MISSING"

        label_tone = label.get("tone") or {}
        pred_tone = (pred or {}).get("tone") or {}
        masked = set(label.get("masked_axes") or [])

        row = {
            "message_id": mid,
            "language": label.get("language") or (pred or {}).get("language"),
            "thread_id": thread_id,
            "fingerprint": fingerprint,
            "label_verdict": label_verdict,
            "pred_verdict": pred_verdict,
            "confidence": (pred or {}).get("confidence"),
            "label_acts": "|".join(label.get("acts") or []),
            "pred_acts": "|".join((pred or {}).get("acts") or []),
            "authored_text": short_text(authored),
        }

        for ax in AXES:
            lv = None if ax in masked else label_tone.get(ax)
            pv = pred_tone.get(ax)

            row[f"label_{ax}"] = lv
            row[f"pred_{ax}"] = pv
            row[f"error_{ax}"] = (
                None if lv is None or pv is None else pv - lv
            )
            row[f"abs_error_{ax}"] = (
                None if lv is None or pv is None else abs(pv - lv)
            )

        rows.append(row)

    # Axis diagnostics.
    axis_summary = {}
    worst_rows = []

    for ax in AXES:
        eligible = 0
        abs_error_sum = 0.0
        exact = 0
        within_one = 0
        scored_count = 0
        dodges = 0

        signed_errors = []
        label_hist = Counter()
        pred_hist = Counter()

        confusion = {
            str(i): {str(j): 0 for j in range(1, 6)}
            for i in range(1, 6)
        }

        for row in rows:
            lv = row[f"label_{ax}"]

            if lv is None or row["label_verdict"] != "SCORED":
                continue

            eligible += 1
            label_hist[int(lv)] += 1

            pv = row[f"pred_{ax}"]

            if row["pred_verdict"] != "SCORED" or pv is None:
                dodges += 1
                abs_error_sum += DODGE_COST
                continue

            scored_count += 1
            pv = int(pv)

            pred_hist[pv] += 1

            err = pv - int(lv)
            ae = abs(err)

            signed_errors.append(err)
            abs_error_sum += ae
            exact += int(ae == 0)
            within_one += int(ae <= 1)

            confusion[str(int(lv))][str(pv)] += 1

            if ae >= 2:
                worst_rows.append((ae, ax, row))

        axis_summary[ax] = {
            "eligible": eligible,
            "scored_predictions": scored_count,
            "dodges": dodges,
            "mae_penalized": round(
                safe_div(abs_error_sum, eligible), 4
            ),
            "exact_accuracy": round(
                safe_div(exact, eligible), 4
            ),
            "off_by_one_accuracy": round(
                safe_div(within_one, eligible), 4
            ),
            "mean_signed_error_on_scored": round(
                safe_div(sum(signed_errors), len(signed_errors)), 4
            ),
            "label_hist": {
                str(i): label_hist[i]
                for i in range(1, 6)
            },
            "pred_hist": {
                str(i): pred_hist[i]
                for i in range(1, 6)
            },
            "confusion": confusion,
        }

    # Communicative acts.
    act_summary = {}
    act_f1s = []

    for act in ACTS:
        tp = fp = fn = 0

        for row in rows:
            gt = set(filter(None, row["label_acts"].split("|")))
            pr = (
                set(filter(None, row["pred_acts"].split("|")))
                if row["pred_verdict"] == "SCORED"
                else set()
            )

            tp += int(act in gt and act in pr)
            fp += int(act not in gt and act in pr)
            fn += int(act in gt and act not in pr)

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        score = f1(precision, recall)

        act_f1s.append(score)

        act_summary[act] = {
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(score, 4),
        }

    # Abstention diagnostics.
    true_abstain = 0
    dodge = 0
    over_claim = 0
    scored_correctly = 0

    for row in rows:
        gt_abstain = (
            row["label_verdict"] == "INSUFFICIENT_EVIDENCE"
        )
        pred_abstain = row["pred_verdict"] != "SCORED"

        if gt_abstain and pred_abstain:
            true_abstain += 1
        elif not gt_abstain and pred_abstain:
            dodge += 1
        elif gt_abstain and not pred_abstain:
            over_claim += 1
        else:
            scored_correctly += 1

    abstention_precision = safe_div(
        true_abstain,
        true_abstain + dodge,
    )
    abstention_recall = safe_div(
        true_abstain,
        true_abstain + over_claim,
    )

    n_true_abstain = sum(
        row["label_verdict"] == "INSUFFICIENT_EVIDENCE"
        for row in rows
    )
    n_scorable = sum(
        row["label_verdict"] == "SCORED"
        for row in rows
    )

    abstention_summary = {
        "true_abstain": true_abstain,
        "dodge": dodge,
        "over_claim": over_claim,
        "scorable_scored": scored_correctly,
        "precision": round(abstention_precision, 4),
        "recall": round(abstention_recall, 4),
        "f1": round(
            f1(abstention_precision, abstention_recall),
            4,
        ),
        "over_claim_rate": round(
            safe_div(over_claim, n_true_abstain),
            4,
        ),
        "coverage_of_scorable": round(
            safe_div(scored_correctly, n_scorable),
            4,
        ),
    }

    # Per-language diagnostics: intended to expose regressions,
    # not to justify per-example tuning.
    by_language = {}
    languages = sorted(
        {
            row["language"]
            for row in rows
            if row["language"]
        }
    )

    for lang in languages:
        lang_rows = [
            row
            for row in rows
            if row["language"] == lang
        ]

        per_axis = {}

        for axis in AXES:
            values = []
            within = 0

            for row in lang_rows:
                lv = row[f"label_{axis}"]
                pv = row[f"pred_{axis}"]

                if (
                    row["label_verdict"] != "SCORED"
                    or lv is None
                ):
                    continue

                if (
                    row["pred_verdict"] != "SCORED"
                    or pv is None
                ):
                    values.append(DODGE_COST)
                else:
                    ae = abs(int(pv) - int(lv))
                    values.append(ae)
                    within += int(ae <= 1)

            per_axis[axis] = {
                "n": len(values),
                "mae_penalized": round(
                    safe_div(sum(values), len(values)),
                    4,
                ),
                "off_by_one_accuracy": round(
                    safe_div(within, len(values)),
                    4,
                ),
            }

        by_language[lang] = {
            "n_labels": len(lang_rows),
            "axes": per_axis,
        }

    duplicate_fingerprint_groups = [
        mids
        for mids in fingerprint_groups.values()
        if len(mids) > 1
    ]
    duplicate_thread_groups = [
        mids
        for mids in thread_groups.values()
        if len(mids) > 1
    ]

    leakage_summary = {
        "labelled_messages": len(rows),
        "unique_authored_fingerprints": len(
            fingerprint_groups
        ),
        "duplicate_fingerprint_groups": len(
            duplicate_fingerprint_groups
        ),
        "messages_in_duplicate_fingerprint_groups": sum(
            len(group)
            for group in duplicate_fingerprint_groups
        ),
        "max_fingerprint_group_size": max(
            (
                len(group)
                for group in duplicate_fingerprint_groups
            ),
            default=1,
        ),
        "unique_threads": len(thread_groups),
        "multi_message_thread_groups": len(
            duplicate_thread_groups
        ),
        "max_labelled_messages_in_thread": max(
            (
                len(group)
                for group in duplicate_thread_groups
            ),
            default=1,
        ),
        "grouping_recommendation": (
            "Keep both thread_id and authored-text fingerprint "
            "groups intact when building any validation split."
        ),
    }

    summary = {
        "purpose": (
            "development-only public calibration diagnostics; "
            "never imported by the runtime pipeline"
        ),
        "n_public_labels": len(rows),
        "axes": axis_summary,
        "acts": {
            "macro_f1": round(
                safe_div(sum(act_f1s), len(act_f1s)),
                4,
            ),
            "per_act": act_summary,
        },
        "abstention": abstention_summary,
        "per_language": by_language,
        "leakage_risk": leakage_summary,
    }

    args.analysis_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    dump_json(
        args.analysis_dir / "summary.json",
        summary,
    )

    fieldnames = list(rows[0].keys()) if rows else []

    with (
        args.analysis_dir / "calibration_view.csv"
    ).open(
        "w",
        encoding="utf-8",
        newline="",
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    worst_rows.sort(
        key=lambda item: (
            -item[0],
            item[1],
            item[2]["message_id"],
        )
    )

    with (
        args.analysis_dir / "large_axis_errors.jsonl"
    ).open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as fh:
        for ae, axis, row in worst_rows:
            fh.write(
                json.dumps(
                    {
                        "message_id": row["message_id"],
                        "language": row["language"],
                        "axis": axis,
                        "label": row[f"label_{axis}"],
                        "prediction": row[
                            f"pred_{axis}"
                        ],
                        "abs_error": ae,
                        "thread_id": row["thread_id"],
                        "fingerprint": row["fingerprint"],
                        "authored_text": row[
                            "authored_text"
                        ],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )

    print(
        json.dumps(
            {
                "analysis_dir": str(
                    args.analysis_dir
                ),
                "acts_macro_f1": summary[
                    "acts"
                ]["macro_f1"],
                "abstention": abstention_summary,
                "axis_mae": {
                    ax: axis_summary[ax][
                        "mae_penalized"
                    ]
                    for ax in AXES
                },
                "axis_bias": {
                    ax: axis_summary[ax][
                        "mean_signed_error_on_scored"
                    ]
                    for ax in AXES
                },
                "leakage_risk": leakage_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
