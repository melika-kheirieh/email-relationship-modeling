#!/usr/bin/env python3
"""Prepare deterministic external FR/NL diagnostic samples."""

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

API = "https://datasets-server.huggingface.co"
SEED = "email-pipeline-fr-nl-v2"
MASSIVE = "AmazonScience/massive"
EUROCHEF = "BenTouss/eurochef-cs"
INTENTS = {"email_sendemail", "email_query", "email_addcontact", "email_querycontact"}

def is_within(path, root):
    path = path.resolve()
    root = root.resolve()
    return path == root or root in path.parents

def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()

def fetch(endpoint, params, cache_dir):
    url = f"{API}/{endpoint}?{urllib.parse.urlencode(params)}"
    cached = cache_dir / f"{digest(url)}.json" if cache_dir else None
    if cached and cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "email-pipeline-fr-nl/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(payload), encoding="utf-8")
            return payload
        except urllib.error.HTTPError as exc:
            if attempt == 3 or 400 <= exc.code < 500:
                raise
            time.sleep(1 + attempt)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)

def rows(dataset, config, split, cache_dir):
    result, features, offset = [], [], 0
    while True:
        page = fetch("rows", {"dataset": dataset, "config": config, "split": split,
                              "offset": offset, "length": 100}, cache_dir)
        features = features or page.get("features", [])
        batch = page.get("rows", [])
        result.extend(item["row"] for item in batch)
        offset += len(batch)
        if not batch or offset >= page.get("num_rows_total", len(result)):
            return result, features

def decode(items, features):
    labels = {}
    for feature in features:
        kind = feature.get("type", {})
        if kind.get("_type") in {"List", "Sequence"}:
            kind = kind.get("feature", {})
        if kind.get("_type") == "ClassLabel":
            labels[feature["name"]] = kind.get("names", [])
    output = []
    for item in items:
        row = dict(item)
        for key, names in labels.items():
            value = row.get(key)
            if isinstance(value, int) and 0 <= value < len(names):
                row[key] = names[value]
            elif isinstance(value, list):
                row[key] = [names[x] if isinstance(x, int) and x < len(names) else x for x in value]
        output.append(row)
    return output

def write_jsonl(path, items):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                            for row in items), encoding="utf-8")

def prepare_massive(args):
    locales = ("en-US", "fr-FR", "nl-NL")
    by_locale = {}
    for locale in locales:
        data, features = rows(MASSIVE, locale, "test", args.cache_dir)
        data = [row for row in decode(data, features) if row.get("intent") in INTENTS]
        by_locale[locale] = {str(row["id"]): row for row in data}
    common = set.intersection(*(set(data) for data in by_locale.values()))
    ranked = sorted(common, key=lambda value: digest(f"{args.seed}|massive|{value}"))
    selected, counts = [], defaultdict(int)
    for identifier in ranked:
        intent = by_locale["en-US"][identifier]["intent"]
        if counts[intent] < 2:
            selected.append(identifier)
            counts[intent] += 1
        if len(selected) == args.massive_pairs:
            break
    selected += [item for item in ranked if item not in selected][:args.massive_pairs - len(selected)]
    output = [{"source": MASSIVE, "source_split": "test", "id": identifier,
               "intent": by_locale["en-US"][identifier]["intent"],
               "en": by_locale["en-US"][identifier]["utt"],
               "fr": by_locale["fr-FR"][identifier]["utt"],
               "nl": by_locale["nl-NL"][identifier]["utt"]} for identifier in selected]
    write_jsonl(args.output_dir / "massive_email_parallel.jsonl", output)
    return {"configs": list(locales), "split": "test", "eligible": len(common),
            "selected": len(output), "selected_ids": selected,
            "selection_sha256": digest("\n".join(selected))}

def try_prepare_massive(args):
    # The Dataset Viewer no longer serves script-based datasets such as MASSIVE;
    # record that instead of losing the independent EuroChef+ sample.
    try:
        return prepare_massive(args)
    except urllib.error.HTTPError as exc:
        reason = f"Dataset Viewer HTTP {exc.code} for {MASSIVE}"
        print(f"warning: MASSIVE unavailable ({reason}); continuing with EuroChef+",
              file=sys.stderr)
        return {"status": "UNAVAILABLE", "reason": reason}

def language(value):
    if isinstance(value, str):
        return {"fr": "French", "nl": "Dutch"}.get(value.lower(), value)
    return {1: "French", 2: "Dutch"}.get(value, str(value))

def prepare_eurochef(args):
    inventory = fetch("splits", {"dataset": EUROCHEF}, args.cache_dir)["splits"]
    source_splits = sorted(
        ({"config": source["config"], "split": source["split"]} for source in inventory),
        key=lambda source: (source["config"], source["split"]),
    )
    candidates = []
    for source in inventory:
        data, features = rows(EUROCHEF, source["config"], source["split"], args.cache_dir)
        for row in decode(data, features):
            lang = language(row.get("language"))
            if lang in {"French", "Dutch"}:
                tags = row.get("tags") or []
                candidates.append({"source": EUROCHEF, "source_config": source["config"],
                    "source_split": source["split"], "message": row["message"], "language": lang,
                    "tags": tags if isinstance(tags, list) else [tags]})
    selected = []
    for lang in ("French", "Dutch"):
        pool = [row for row in candidates if row["language"] == lang]
        chosen, seen = [], set()
        quota = max(1, args.eurochef_per_language // 5)
        buckets = ("urgent", "low_priority", "aggressive", "frustrated", "other")
        for bucket in buckets:
            eligible = pool if bucket == "other" else [row for row in pool if bucket in row["tags"]]
            ranked = sorted(eligible, key=lambda row: digest(f"{args.seed}|eurochef|{lang}|{bucket}|{row['message']}"))
            for row in ranked:
                row_hash = digest(row["message"])
                if row_hash not in seen:
                    chosen.append({**row, "diagnostic_bucket": bucket, "source_text_sha256": row_hash})
                    seen.add(row_hash)
                if sum(item["diagnostic_bucket"] == bucket for item in chosen) >= quota:
                    break
        if len(chosen) < args.eurochef_per_language:
            ranked = sorted(pool, key=lambda row: digest(f"{args.seed}|eurochef|fill|{lang}|{row['message']}"))
            for row in ranked:
                row_hash = digest(row["message"])
                if row_hash not in seen:
                    chosen.append({**row, "diagnostic_bucket": "fill", "source_text_sha256": row_hash})
                    seen.add(row_hash)
                if len(chosen) == args.eurochef_per_language:
                    break
        selected.extend(chosen[:args.eurochef_per_language])
    write_jsonl(args.output_dir / "eurochef_fr_nl.jsonl", selected)
    hashes = [row["source_text_sha256"] for row in selected]
    return {"source_splits": source_splits,
            "eligible": len(candidates), "selected": len(selected),
            "selected_by_language": {lang: sum(row["language"] == lang for row in selected)
                                     for lang in ("French", "Dutch")},
            "selection_sha256": digest("\n".join(hashes))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--massive-pairs", type=int, default=16)
    parser.add_argument("--eurochef-per-language", type=int, default=20)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    for destination in (args.output_dir, args.cache_dir):
        if destination and is_within(destination, repo):
            parser.error("experiment output and cache directories must be outside the repository")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "diagnostic_only": True,
        "email_pipeline_reference_labels_used": False,
        "sources": [{"dataset": MASSIVE, "license": "CC BY 4.0"},
                    {"dataset": EUROCHEF, "license": "MIT"}],
        "massive": try_prepare_massive(args), "eurochef": prepare_eurochef(args)}
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
