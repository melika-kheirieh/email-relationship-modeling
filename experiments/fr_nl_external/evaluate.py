#!/usr/bin/env python3
"""Evaluate current heuristics on prepared external FR/NL samples."""

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def is_within(path, root):
    path = path.resolve()
    root = root.resolve()
    return path == root or root in path.parents


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def evaluate_massive(rows, score_acts):
    totals, requests, patterns, inconsistent = Counter(), Counter(), Counter(), []
    for row in rows:
        result = {}
        for lang in ("en", "fr", "nl"):
            result[lang] = "REQUEST" in score_acts(row[lang])
            totals[lang] += 1
            requests[lang] += result[lang]
        patterns["/".join(f"{lang}:{int(result[lang])}" for lang in ("en", "fr", "nl"))] += 1
        if len(set(result.values())) > 1:
            inconsistent.append({"id": row["id"], "intent": row["intent"], "outcomes": result,
                                 "en": row["en"], "fr": row["fr"], "nl": row["nl"]})
    return {"request_rates": {lang: round(requests[lang] / totals[lang], 4) for lang in totals},
            "patterns": dict(patterns), "inconsistent": inconsistent,
            "note": "MASSIVE intent is diagnostic, not Email Intelligence Pipeline ground truth."}


def tagged(items, axis, tags):
    output = {}
    for tag in tags:
        values = [item["tone"][axis] for item in items if tag in item["tags"]]
        output[tag] = {"n": len(values), "mean": round(statistics.mean(values), 3) if values else None,
                       "hist": dict(sorted(Counter(values).items()))}
    return output


def evaluate_eurochef(rows, tone_heuristic):
    groups = defaultdict(list)
    for row in rows:
        tone, acts = tone_heuristic(row["message"])
        groups[row["language"]].append({**row, "tone": tone, "acts": acts})
    summary = {}
    for lang, items in sorted(groups.items()):
        summary[lang] = {"n": len(items),
            "request_rate": round(sum("REQUEST" in item["acts"] for item in items) / len(items), 4),
            "urgency_by_tag": tagged(items, "urgency", ("urgent", "normal", "low_priority")),
            "warmth_by_tag": tagged(items, "warmth", ("aggressive", "frustrated"))}
    return {"by_language": summary,
            "note": "EuroChef+ tags are diagnostics, not Email Intelligence Pipeline tone labels."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    if not (repo / "submission/src").is_dir():
        parser.error("--repo-root is not the Email Intelligence Pipeline repository")
    output = args.output or args.data_dir / "report.json"
    if is_within(args.data_dir, repo):
        parser.error("experiment data directory must be outside the repository")
    if is_within(output, repo):
        parser.error("report output path must be outside the repository")
    sys.path.insert(0, str(repo))
    from submission.src.pipeline import tone_heuristic
    from submission.src.tone import score_acts
    massive_path = args.data_dir / "massive_email_parallel.jsonl"
    massive = (evaluate_massive(load(massive_path), score_acts) if massive_path.is_file()
               else {"status": "UNAVAILABLE", "note": "MASSIVE sample was not prepared."})
    report = {"diagnostic_only": True,
        "massive": massive,
        "eurochef": evaluate_eurochef(load(args.data_dir / "eurochef_fr_nl.jsonl"), tone_heuristic)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
