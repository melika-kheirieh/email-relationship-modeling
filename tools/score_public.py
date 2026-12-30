#!/usr/bin/env python3
"""Public scorer. The same code decides the hidden result.

Reviewers run this exact script against a withheld label set; only the label
files and the thresholds differ. You can therefore never be failed by a metric
you could not run yourself.

    python3 tools/score_public.py --labels-dir data/reference \
        --input-dir data/input --output-dir submission/output

Exit 0 = all thresholds in the selected track met, 1 = not met, 2 = usage/IO.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

AXES = ("formality", "warmth", "directness", "urgency", "deference")
ACTS = ("REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL")
PAIR_LABELS = ("SAME_PARTY", "DIFFERENT_PARTY", "POSSIBLE_SAME_PARTY")

# Cost charged for abstaining on a message the labels say was scorable.
# Published so the trade-off is explicit: abstaining beats guessing exactly
# when your own expected absolute error on that message exceeds 2.0.
DODGE_IMPUTED_ERROR = 2.0

THRESHOLDS = {
    "pair_macro_f1": (0.80, "min"),
    "hard_merge_precision": (0.97, "min"),
    "mean_axis_mae": (0.70, "max"),
    "worst_axis_mae": (0.90, "max"),
    "mean_off_by_one": (0.80, "min"),
    "acts_macro_f1": (0.70, "min"),
    "abstention_f1": (0.70, "min"),
    "over_claim_rate": (0.10, "max"),
    "coverage_of_scorable": (0.90, "min"),
}


def jl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
            if l.strip()]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score_parties(labels, out_dir: Path):
    assigns = {r["occurrence_id"]: r["party_id"]
               for r in jl(out_dir / "party_assignments.jsonl")}
    party_of = assigns
    poss = set()
    for r in jl(out_dir / "possible_same_party.jsonl"):
        poss.add(tuple(sorted((r["left_party_id"], r["right_party_id"]))))

    matrix, missing = Counter(), 0
    for row in labels:
        lo, ro = row["left_occurrence_id"], row["right_occurrence_id"]
        truth = row["label"]
        if lo not in party_of or ro not in party_of:
            missing += 1
            pred = "DIFFERENT_PARTY"
        elif party_of[lo] == party_of[ro]:
            pred = "SAME_PARTY"
        elif tuple(sorted((party_of[lo], party_of[ro]))) in poss:
            pred = "POSSIBLE_SAME_PARTY"
        else:
            pred = "DIFFERENT_PARTY"
        matrix[(truth, pred)] += 1

    per, f1s = {}, []
    for lab in PAIR_LABELS:
        tp = matrix[(lab, lab)]
        fp = sum(matrix[(o, lab)] for o in PAIR_LABELS if o != lab)
        fn = sum(matrix[(lab, o)] for o in PAIR_LABELS if o != lab)
        p, r, f = prf(tp, fp, fn)
        per[lab] = {"precision": p, "recall": r, "f1": f, "support": tp + fn}
        f1s.append(f)

    # Hard-merge precision: of everything you MERGED, how much should not have
    # been merged. This is the metric that punishes an over-eager resolver.
    merged_tp = matrix[("SAME_PARTY", "SAME_PARTY")]
    merged_all = sum(matrix[(o, "SAME_PARTY")] for o in PAIR_LABELS)
    return {
        "pair_macro_f1": sum(f1s) / len(f1s),
        "hard_merge_precision": merged_tp / merged_all if merged_all else 0.0,
        "missing_assignments": missing,
        "per_class": per,
        "confusion": {f"{t}->{p}": c for (t, p), c in sorted(matrix.items())},
    }


def score_tone(labels, out_dir: Path):
    obs = {r["message_id"]: r for r in jl(out_dir / "tone_observations.jsonl")}
    S = [t for t in labels if t["verdict"] == "SCORED"]
    A = [t for t in labels if t["verdict"] == "INSUFFICIENT_EVIDENCE"]

    true_abstain = dodge = over_claim = 0
    for t in S:
        p = obs.get(t["message_id"])
        if p is None or p.get("verdict") == "INSUFFICIENT_EVIDENCE":
            dodge += 1
    for t in A:
        p = obs.get(t["message_id"])
        if p is not None and p.get("verdict") == "SCORED":
            over_claim += 1
        else:
            true_abstain += 1

    axis = {}
    for ax in AXES:
        # Masked axes are excluded from the denominator: where our own
        # adjudication could not reproduce the authored value, we do not grade.
        elig = [t for t in S if ax not in (t.get("masked_axes") or [])
                and (t.get("tone") or {}).get(ax) is not None]
        if not elig:
            axis[ax] = {"n": 0}
            continue
        err_sum, hits, scored_n = 0.0, 0, 0
        conf = Counter()
        for t in elig:
            gt = t["tone"][ax]
            p = obs.get(t["message_id"])
            if p is None or p.get("verdict") != "SCORED" or not p.get("tone"):
                err_sum += DODGE_IMPUTED_ERROR
                continue
            pv = p["tone"].get(ax)
            if not isinstance(pv, int):
                err_sum += DODGE_IMPUTED_ERROR
                continue
            scored_n += 1
            err_sum += abs(pv - gt)
            conf[(gt, pv)] += 1
            if abs(pv - gt) <= 1:
                hits += 1
        axis[ax] = {
            "n": len(elig), "n_scored": scored_n,
            "mae_penalised": err_sum / len(elig),
            "off_by_one_accuracy": hits / len(elig),
            "confusion": {f"{g}->{p}": c for (g, p), c in sorted(conf.items())},
        }

    maes = [v["mae_penalised"] for v in axis.values() if v.get("n")]
    obo = [v["off_by_one_accuracy"] for v in axis.values() if v.get("n")]

    # Acts. A dodge contributes an empty prediction (all FN); an over-claim
    # contributes its predicted acts as FP. Two separate penalty channels.
    tp = Counter(); fp = Counter(); fn = Counter()
    for t in labels:
        gt = set(t.get("acts") or [])
        p = obs.get(t["message_id"])
        pr = set(p.get("acts") or []) if p and p.get("verdict") == "SCORED" else set()
        for act in ACTS:
            if act in gt and act in pr:
                tp[act] += 1
            elif act in pr:
                fp[act] += 1
            elif act in gt:
                fn[act] += 1
    per_act, f1s = {}, []
    for act in ACTS:
        p, r, f = prf(tp[act], fp[act], fn[act])
        per_act[act] = {"precision": p, "recall": r, "f1": f,
                        "support": tp[act] + fn[act]}
        f1s.append(f)

    ab_p = true_abstain / (true_abstain + dodge) if true_abstain + dodge else 0.0
    ab_r = true_abstain / (true_abstain + over_claim) if true_abstain + over_claim else 0.0
    ab_f = 2 * ab_p * ab_r / (ab_p + ab_r) if ab_p + ab_r else 0.0

    labelled_message_ids = {t["message_id"] for t in labels}
    scored_preds = defaultdict(list)
    for message_id, p in obs.items():
        if message_id not in labelled_message_ids:
            continue
        if p.get("verdict") == "SCORED" and p.get("tone"):
            for ax in AXES:
                if isinstance(p["tone"].get(ax), int):
                    scored_preds[ax].append(p["tone"][ax])

    return {
        "mean_axis_mae": sum(maes) / len(maes) if maes else 9.9,
        "worst_axis_mae": max(maes) if maes else 9.9,
        "mean_off_by_one": sum(obo) / len(obo) if obo else 0.0,
        "per_axis": axis,
        "acts_macro_f1": sum(f1s) / len(f1s),
        "per_act": per_act,
        "abstention": {
            "true_abstain": true_abstain, "dodge": dodge, "over_claim": over_claim,
            "precision": ab_p, "recall": ab_r, "f1": ab_f,
            "over_claim_rate": over_claim / len(A) if A else 0.0,
            "coverage_of_scorable": (len(S) - dodge) / len(S) if S else 0.0,
        },
        "predicted_distribution": {
            ax: {"n": len(v), "sd": statistics.pstdev(v) if len(v) > 1 else 0.0,
                 "hist": [Counter(v).get(i, 0) for i in range(1, 6)]}
            for ax, v in sorted(scored_preds.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--input-dir", type=Path, default=None)
    ap.add_argument("--track", choices=("tone", "parties", "all"), default="all")
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--tone-labels", default="public_tone_labels.jsonl")
    ap.add_argument("--pair-labels", default="public_party_pairs.jsonl")
    a = ap.parse_args()

    result: dict = {"track": a.track, "thresholds": {}}
    if a.track in ("parties", "all"):
        result["parties"] = score_parties(jl(a.labels_dir / a.pair_labels),
                                          a.output_dir)
    if a.track in ("tone", "all"):
        result["tone"] = score_tone(jl(a.labels_dir / a.tone_labels), a.output_dir)

    flat = {}
    if "parties" in result:
        flat["pair_macro_f1"] = result["parties"]["pair_macro_f1"]
        flat["hard_merge_precision"] = result["parties"]["hard_merge_precision"]
    if "tone" in result:
        t = result["tone"]
        flat.update({k: t[k] for k in
                     ("mean_axis_mae", "worst_axis_mae", "mean_off_by_one",
                      "acts_macro_f1")})
        flat["abstention_f1"] = t["abstention"]["f1"]
        flat["over_claim_rate"] = t["abstention"]["over_claim_rate"]
        flat["coverage_of_scorable"] = t["abstention"]["coverage_of_scorable"]

    ok = True
    for k, v in flat.items():
        thr, direction = THRESHOLDS[k]
        passed = v >= thr if direction == "min" else v <= thr
        result["thresholds"][k] = {"value": round(v, 4), "threshold": thr,
                                   "direction": direction, "pass": passed}
        ok = ok and passed
    result["pass"] = ok

    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if a.json_out:
        a.json_out.write_text(text + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as e:
        print(json.dumps({"status": "ERROR", "detail": str(e)}), file=sys.stderr)
        sys.exit(2)
