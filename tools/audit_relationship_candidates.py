#!/usr/bin/env python3
"""Development-only audit for explicit structural-relation predicates.

This tool records candidates for human review. It never emits production
relationship edges and never treats tone, titles, frequency, or threading as
structural evidence.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.authored_region import text_part  # noqa: E402


PATTERNS = (
    {
        "name": "french_unnamed_client_instruction",
        "regex": re.compile(r"\bnotre cliente nous charge\b", re.IGNORECASE),
        "relation": "EXTERNAL_COUNSEL_FOR",
        "reason": "unnamed_client_endpoint",
        "endpoint_mode": "unnamed_client",
    },
    {
        "name": "dutch_unnamed_client_instruction",
        "regex": re.compile(
            r"\bonze cliënte geeft ons opdracht\b",
            re.IGNORECASE,
        ),
        "relation": "EXTERNAL_COUNSEL_FOR",
        "reason": "unnamed_client_endpoint",
        "endpoint_mode": "unnamed_client",
    },
    {
        "name": "english_recipient_firm_instruction",
        "regex": re.compile(
            r"\b(?:continue|continued|continuing) instructing your firm\b",
            re.IGNORECASE,
        ),
        "relation": "CLIENT_OF",
        "reason": "referenced_firm_not_canonical_endpoint",
        "endpoint_mode": "recipient_firm",
    },
    {
        "name": "generic_explicit_structural_predicate",
        "regex": re.compile(
            r"\b(?:reports? to|manages?|supervises?|counsel for|lawyer for|"
            r"represents?|client contact for|rend compte à|rapporteert aan|"
            r"vertegenwoordigt)\b",
            re.IGNORECASE,
        ),
        "relation": "UNKNOWN",
        "reason": "body_entities_not_resolved_to_canonical_parties",
        "endpoint_mode": "body_entities",
    },
)


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def audit_relationship_candidates(input_dir: Path, output_dir: Path):
    ledger = {row["message_id"]: row for row in load_jsonl(input_dir / "source_ledger.jsonl")}
    participants = {
        row["message_id"]: row
        for row in load_jsonl(output_dir / "message_participants.jsonl")
    }
    authored_rows = {
        row["message_id"]: row
        for row in load_jsonl(output_dir / "authored_region_report.jsonl")
    }
    candidates = []

    for mid, ledger_row in sorted(ledger.items()):
        participant = participants[mid]
        _, body = text_part((input_dir / ledger_row["eml_path"]).read_bytes())
        authored = "\n".join(
            body[span["span_start"]:span["span_end"]]
            for span in authored_rows[mid].get("authored_spans") or []
        )
        for pattern in PATTERNS:
            for match in pattern["regex"].finditer(authored):
                start = max(0, match.start() - 100)
                end = min(len(authored), match.end() + 140)
                snippet = re.sub(r"\s+", " ", authored[start:end]).strip()
                mode = pattern["endpoint_mode"]
                if mode == "unnamed_client":
                    source_party = None
                    target_parties = [participant["from_party_id"]]
                elif mode == "recipient_firm":
                    source_party = participant["from_party_id"]
                    target_parties = participant.get("to_party_ids") or []
                else:
                    source_party = None
                    target_parties = []

                candidates.append(
                    {
                        "message_id": mid,
                        "authored_evidence_snippet": snippet,
                        "candidate_predicate": match.group(0),
                        "candidate_relation": pattern["relation"],
                        "header_source_party_id": participant["from_party_id"],
                        "candidate_source_party_id": source_party,
                        "candidate_target_party_ids": target_parties,
                        "both_endpoints_unambiguously_resolved": False,
                        "evidence_scope": "current_authored_message",
                        "relation_basis": "explicit_predicate",
                        "production_decision": "REJECT",
                        "rejection_reason": pattern["reason"],
                        "audit_pattern": pattern["name"],
                    }
                )

    return candidates


def candidate_summary(candidates, relationship_edge_count: int):
    return {
        "candidates_found": len(candidates),
        "production_grade_candidates": sum(
            candidate["production_decision"] == "ACCEPT"
            for candidate in candidates
        ),
        "candidate_relations": dict(sorted(Counter(
            candidate["candidate_relation"] for candidate in candidates
        ).items())),
        "rejection_reasons": dict(sorted(Counter(
            candidate["rejection_reason"] for candidate in candidates
        ).items())),
        "relationship_edges_emitted": relationship_edge_count,
        "methodology": (
            "development-only authored-text predicate audit; tone, frequency, "
            "titles, signatures, threading, organisation, and workspace are "
            "not relationship-edge evidence"
        ),
        "decision": "emit_no_edges_without_two_unambiguous_canonical_endpoints",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    candidates = audit_relationship_candidates(args.input_dir, args.output_dir)
    report = {
        "summary": candidate_summary(
            candidates,
            len(load_jsonl(args.output_dir / "relationship_edges.jsonl")),
        ),
        "candidates": candidates,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
