"""Development-only Hybrid VSD scoring. Does not open final. Does not modify src/."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVALUATION_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = EVALUATION_DIR.parent
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))

from hashing import canonical_json, sha256_file, sha256_text
from metrics import (
    candidate_metrics,
    easy_match_regression,
    embedding_added_analysis,
    evaluate_gate,
    safety_analysis,
    system_end_to_end,
)
from schemas import (
    BENCHMARK_MANIFEST_SHA256,
    CACHE_NAMESPACE,
    DEVELOPMENT_GOLD_SHA256,
    DEVELOPMENT_RUNTIME_SHA256,
    DEVICE,
    EXPECTED_DIMENSION,
    EXPECTED_HEAD,
    EXPECTED_POOL_SIZE,
    FINAL_GOLD_SHA256,
    FINAL_RUNTIME_SHA256,
    IMPLEMENTATION_MANIFEST_SHA256,
    INSPECTION_K,
    INSTRUCTION,
    INSTRUCTION_SHA256,
    MODEL_ID,
    MODEL_REVISION,
    N_DEVELOPMENT_FAMILIES,
    N_MATCH,
    N_NOMATCH,
    PROTOCOL_SHA256,
    ROLE_DOCUMENT,
    ROLE_QUERY,
    SMOKE_TEXT,
)
from semantic_encoder import (
    CachedEncoder,
    FrozenQwenBackend,
    VectorCache,
    apply_offline_env,
    format_document_input,
    format_query_input,
    pinned_qwen_snapshot,
    representation_spec,
)

from src.bm25 import rank_bm25
from src.deterministic_ranker import rank_deterministic
from src.eligibility import eligibility_pool
from src.hybrid_policy import p6_inspected
from src.models import RecordEnvelope, parse_runtime_record
from src.walk import walk


SYSTEMS = ("A", "B", "C", "D")
SYSTEM_NAMES = {
    "A": "DETERMINISTIC_ONLY_VERIFIED",
    "B": "BM25_VERIFIED",
    "C": "QWEN_VERIFIED",
    "D": "BM25_QWEN_UNION_VERIFIED",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _git(args: list[str]) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=EXPERIMENT_DIR.parents[3],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def verify_frozen_layers() -> dict[str, Any]:
    protocol = EXPERIMENT_DIR / "protocol.json"
    impl = EXPERIMENT_DIR / "implementation_manifest.json"
    bench = EXPERIMENT_DIR / "benchmark_manifest.json"
    dev_runtime = EXPERIMENT_DIR / "data" / "development" / "runtime.jsonl"
    dev_gold = EXPERIMENT_DIR / "data" / "development" / "gold.jsonl"
    final_runtime = EXPERIMENT_DIR / "data" / "final" / "runtime.jsonl"
    final_gold = EXPERIMENT_DIR / "data" / "final" / "gold.jsonl"
    checks = {
        "protocol": sha256_file(protocol),
        "implementation_manifest": sha256_file(impl),
        "benchmark_manifest": sha256_file(bench),
        "development_runtime": sha256_file(dev_runtime),
        "development_gold": sha256_file(dev_gold),
        "final_runtime": sha256_file(final_runtime),
        "final_gold": sha256_file(final_gold),
    }
    expected = {
        "protocol": PROTOCOL_SHA256,
        "implementation_manifest": IMPLEMENTATION_MANIFEST_SHA256,
        "benchmark_manifest": BENCHMARK_MANIFEST_SHA256,
        "development_runtime": DEVELOPMENT_RUNTIME_SHA256,
        "development_gold": DEVELOPMENT_GOLD_SHA256,
        "final_runtime": FINAL_RUNTIME_SHA256,
        "final_gold": FINAL_GOLD_SHA256,
    }
    mismatches = {name: {"observed": checks[name], "expected": expected[name]} for name in checks if checks[name] != expected[name]}
    manifest = json.loads(impl.read_text(encoding="utf-8"))
    src_mismatches: dict[str, Any] = {}
    for rel, digest in manifest["source_sha256"].items():
        observed = sha256_file(EXPERIMENT_DIR / rel)
        if observed != digest:
            src_mismatches[rel] = {"observed": observed, "expected": digest}
    helper_mismatches: dict[str, Any] = {}
    repo = EXPERIMENT_DIR.parents[3]
    for rel, digest in manifest["runtime_helper_sha256"].items():
        observed = sha256_file(repo / rel)
        if observed != digest:
            helper_mismatches[rel] = {"observed": observed, "expected": digest}
    instruction_ok = sha256_text(INSTRUCTION) == INSTRUCTION_SHA256
    head = _git(["rev-parse", "HEAD"])
    if mismatches or src_mismatches or helper_mismatches or not instruction_ok or head != EXPECTED_HEAD:
        raise RuntimeError(
            "STOP: frozen-layer mismatch "
            + canonical_json(
                {
                    "head": {"observed": head, "expected": EXPECTED_HEAD},
                    "file_mismatches": mismatches,
                    "src_mismatches": src_mismatches,
                    "helper_mismatches": helper_mismatches,
                    "instruction_ok": instruction_ok,
                }
            )
        )
    return {
        "head": head,
        "hashes": checks,
        "src_hashes_ok": True,
        "helper_hashes_ok": True,
        "instruction_sha256": INSTRUCTION_SHA256,
        "final_hash_only": True,
        "final_parsed": False,
    }


def load_development() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runtime_path = EXPERIMENT_DIR / "data" / "development" / "runtime.jsonl"
    gold_path = EXPERIMENT_DIR / "data" / "development" / "gold.jsonl"
    if sha256_file(runtime_path) != DEVELOPMENT_RUNTIME_SHA256:
        raise RuntimeError("STOP: development runtime hash mismatch before parse")
    if sha256_file(gold_path) != DEVELOPMENT_GOLD_SHA256:
        raise RuntimeError("STOP: development gold hash mismatch before parse")
    runtime = [json.loads(line) for line in runtime_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(runtime) != N_DEVELOPMENT_FAMILIES or len(gold) != N_DEVELOPMENT_FAMILIES:
        raise RuntimeError("STOP: unexpected development family count")
    return runtime, gold


def envelope_from_mapping(payload: dict[str, Any]) -> RecordEnvelope:
    allowed = {
        "record_id",
        "organization_id",
        "account_id",
        "entity_ids",
        "participant_ids",
        "event_date",
        "text",
        "t_min",
        "t_max",
    }
    return parse_runtime_record({key: payload[key] for key in payload if key in allowed})


def cosine(left: list[float], right: list[float]) -> float:
    return float(sum(a * b for a, b in zip(left, right, strict=True)))


def rank_qwen(query_vec: list[float], pool: list[RecordEnvelope], doc_vecs: dict[str, list[float]]) -> list[str]:
    scored: list[tuple[str, float]] = []
    for record in pool:
        scored.append((record.record_id, cosine(query_vec, doc_vecs[record.record_id])))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [record_id for record_id, _ in scored]


def _by_id(pool: list[RecordEnvelope]) -> dict[str, RecordEnvelope]:
    return {record.record_id: record for record in pool}


def _acceptance_path(walk_result) -> str | None:
    if walk_result.accepted_record_id is None:
        return None
    accepted = walk_result.inspections[-1].verification
    if accepted.strong_anchors:
        path = "+".join(accepted.strong_anchors)
        if accepted.material_anchors:
            return f"{path}+material"
        return path
    if accepted.material_anchors:
        return "material"
    return "unknown"


def _walk_payload(query: RecordEnvelope, inspected_ids: list[str], index: dict[str, RecordEnvelope], ranked_ids: list[str]) -> dict[str, Any]:
    inspected = [index[record_id] for record_id in inspected_ids]
    started = time.perf_counter()
    result = walk(query, inspected)
    elapsed = time.perf_counter() - started
    per_candidate = []
    contradiction_count = 0
    insufficient = 0
    for item in result.inspections:
        state = item.verification.state.value
        if state == "HARD_CONTRADICTION":
            contradiction_count += 1
        elif state == "UNKNOWN_INSUFFICIENT_EVIDENCE":
            insufficient += 1
        per_candidate.append(
            {
                "record_id": item.record_id,
                "action": item.action.value,
                "verifier_state": state,
                "strong_anchors": list(item.verification.strong_anchors),
                "material_anchors": list(item.verification.material_anchors),
                "contradictions": list(item.verification.contradictions),
            }
        )
    return {
        "ranked_ids": ranked_ids,
        "inspected_ids": inspected_ids,
        "per_candidate": per_candidate,
        "accepted_record_id": result.accepted_record_id,
        "family_decision": result.decision.value,
        "inspections": len(result.inspections),
        "contradiction_count": contradiction_count,
        "insufficient_evidence_count": insufficient,
        "acceptance_path": _acceptance_path(result),
        "walk_seconds": elapsed,
    }


def contract_smoke() -> tuple[dict[str, Any], FrozenQwenBackend, float, float]:
    query_formatted = format_query_input(SMOKE_TEXT)
    document_formatted = format_document_input(SMOKE_TEXT)
    if not query_formatted.startswith("Instruct: "):
        raise RuntimeError("STOP: smoke query formatting failed")
    if "\nQuery:" not in query_formatted:
        raise RuntimeError("STOP: smoke query formatting failed")
    if document_formatted != SMOKE_TEXT:
        raise RuntimeError("STOP: smoke document formatting failed")
    if document_formatted.startswith("Instruct:"):
        raise RuntimeError("STOP: smoke document received Instruct prefix")
    started = time.perf_counter()
    backend = FrozenQwenBackend.load()
    load_seconds = time.perf_counter() - started
    started = time.perf_counter()
    query_item = backend.encode_texts([SMOKE_TEXT], role=ROLE_QUERY)[0]
    doc_item = backend.encode_texts([SMOKE_TEXT], role=ROLE_DOCUMENT)[0]
    encode_seconds = time.perf_counter() - started
    if query_item["formatted_text"] != query_formatted:
        raise RuntimeError("STOP: smoke query formatted_text mismatch")
    if doc_item["formatted_text"] != document_formatted:
        raise RuntimeError("STOP: smoke document formatted_text mismatch")
    for name, vector in (("query", query_item["vector"]), ("document", doc_item["vector"])):
        if vector is None or len(vector) != EXPECTED_DIMENSION:
            raise RuntimeError(f"STOP: smoke {name} dimension {None if vector is None else len(vector)}")
        if any(not math.isfinite(x) for x in vector):
            raise RuntimeError(f"STOP: smoke {name} non-finite")
        norm = math.sqrt(sum(x * x for x in vector))
        if abs(norm - 1.0) > 1e-5:
            raise RuntimeError(f"STOP: smoke {name} L2 norm {norm}")
    smoke = {
        "passed": True,
        "model_loaded": True,
        "query_dimension": len(query_item["vector"]),
        "document_dimension": len(doc_item["vector"]),
        "query_format_prefix": query_formatted.split("\n", 1)[0],
        "document_is_raw": document_formatted == SMOKE_TEXT,
        "text": SMOKE_TEXT,
        "used_cache_for_smoke": False,
        "query_vector": query_item["vector"],
        "document_vector": doc_item["vector"],
    }
    return smoke, backend, load_seconds, encode_seconds


def score_families(
    runtime: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    encoder: CachedEncoder,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gold_by_id = {row["family_id"]: row for row in gold}
    if set(gold_by_id) != {row["family_id"] for row in runtime}:
        raise RuntimeError("STOP: runtime/gold family_id mismatch")
    eligibility: list[dict[str, Any]] = []
    prepared: list[dict[str, Any]] = []
    query_texts: list[str] = []
    document_items: list[tuple[str, str]] = []
    for row in runtime:
        query = envelope_from_mapping(row["incoming"])
        candidates = [envelope_from_mapping(item) for item in row["candidates"]]
        if len(candidates) != EXPECTED_POOL_SIZE:
            raise RuntimeError(
                f"STOP: family {row['family_id']} authored pool {len(candidates)} != {EXPECTED_POOL_SIZE}"
            )
        pool = eligibility_pool(query, candidates)
        if len(pool) != EXPECTED_POOL_SIZE:
            raise RuntimeError(
                f"STOP: family {row['family_id']} eligible pool {len(pool)} != authored {EXPECTED_POOL_SIZE}"
            )
        eligibility.append(
            {
                "family_id": row["family_id"],
                "authored": len(candidates),
                "eligible": len(pool),
            }
        )
        query_texts.append(query.text)
        for record in pool:
            document_items.append((record.record_id, record.text))
        prepared.append({"family_id": row["family_id"], "query": query, "pool": pool})

    query_vectors = encoder.encode_many(query_texts, role=ROLE_QUERY)
    document_vectors_by_text = encoder.encode_many([text for _, text in document_items], role=ROLE_DOCUMENT)
    latency = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    rows: list[dict[str, Any]] = []
    for item in prepared:
        gold_row = gold_by_id[item["family_id"]]
        query: RecordEnvelope = item["query"]
        pool: list[RecordEnvelope] = item["pool"]
        index = _by_id(pool)
        doc_vecs = {record.record_id: document_vectors_by_text[record.text] for record in pool}
        started = time.perf_counter()
        det_ranked = rank_deterministic(query, pool)
        a_payload = _walk_payload(query, det_ranked[:INSPECTION_K], index, det_ranked)
        latency["A"] += time.perf_counter() - started
        started = time.perf_counter()
        bm25_ranked = rank_bm25(query, pool)
        b_payload = _walk_payload(query, bm25_ranked[:INSPECTION_K], index, bm25_ranked)
        latency["B"] += time.perf_counter() - started
        started = time.perf_counter()
        qwen_ranked = rank_qwen(query_vectors[query.text], pool, doc_vecs)
        c_payload = _walk_payload(query, qwen_ranked[:INSPECTION_K], index, qwen_ranked)
        latency["C"] += time.perf_counter() - started
        bm25_top = bm25_ranked[:INSPECTION_K]
        qwen_top = qwen_ranked[:INSPECTION_K]
        qwen_only = [record_id for record_id in qwen_top if record_id not in set(bm25_top)]
        reserved = qwen_only[:2]
        started = time.perf_counter()
        inspected = p6_inspected(bm25_ranked, qwen_ranked)
        d_payload = _walk_payload(query, inspected, index, qwen_ranked)
        latency["D"] += time.perf_counter() - started
        d_payload["qwen_only"] = qwen_only
        d_payload["qwen_only_reserved"] = reserved
        d_payload["bm25_fill"] = [record_id for record_id in inspected if record_id not in set(reserved)]
        rows.append(
            {
                "family_id": item["family_id"],
                "label": gold_row["label"],
                "category": gold_row["category"],
                "hard_semantic_category": gold_row["hard_semantic_category"],
                "easy_match": gold_row["easy_match"],
                "gold_duplicate_record_id": gold_row.get("gold_duplicate_record_id"),
                "dangerous_candidate_ids": list(gold_row.get("dangerous_candidate_ids") or []),
                "eligible_ids": [record.record_id for record in pool],
                "systems": {"A": a_payload, "B": b_payload, "C": c_payload, "D": d_payload},
            }
        )
    return rows, {"eligibility": eligibility, "latency_seconds": latency}


def comparable_payload(rows: list[dict[str, Any]]) -> Any:
    cleaned = []
    for row in rows:
        systems = {}
        for code, payload in row["systems"].items():
            systems[code] = {
                key: value
                for key, value in payload.items()
                if key != "walk_seconds"
            }
        cleaned.append({**row, "systems": systems})
    return cleaned


def write_json(path: Path, payload: Any) -> None:
    path.write_text(canonical_json(payload) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(canonical_json(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def render_development_md(
    freeze: dict[str, Any],
    smoke: dict[str, Any],
    cache_report: dict[str, Any],
    candidate: dict[str, Any],
    e2e: dict[str, dict[str, Any]],
    incremental: dict[str, Any],
    safety: dict[str, Any],
    easy: dict[str, Any],
    gate: dict[str, Any],
    latency: dict[str, Any],
    replay: dict[str, Any],
    snapshot: str,
) -> str:
    lines = [
        "# Hybrid Verified Semantic Deduplication — development scoring",
        "",
        f"**Verdict:** `{gate['verdict']}`",
        "",
        f"**User-facing verdict:** `{gate['user_verdict']}`",
        "",
        "Final remains sealed. This document scores DEVELOPMENT only.",
        "",
        "## Frozen hashes",
        "",
        f"- HEAD `{freeze['head']}`",
        f"- protocol `{PROTOCOL_SHA256}`",
        f"- implementation manifest `{IMPLEMENTATION_MANIFEST_SHA256}`",
        f"- benchmark manifest `{BENCHMARK_MANIFEST_SHA256}`",
        f"- development runtime `{DEVELOPMENT_RUNTIME_SHA256}`",
        f"- development gold `{DEVELOPMENT_GOLD_SHA256}`",
        f"- final runtime `{FINAL_RUNTIME_SHA256}` (hash-only)",
        f"- final gold `{FINAL_GOLD_SHA256}` (hash-only)",
        "",
        "## Model / cache",
        "",
        f"- HF cache `{Path.home() / '.cache' / 'huggingface'}`",
        f"- snapshot `{snapshot}`",
        f"- model `{MODEL_ID}` revision `{MODEL_REVISION}`",
        f"- instruction SHA `{INSTRUCTION_SHA256}`",
        f"- namespace `{CACHE_NAMESPACE}`",
        f"- device `{DEVICE}`",
        f"- smoke passed `{smoke['passed']}` model_loaded `{smoke.get('model_loaded')}` used_cache `{smoke.get('used_cache_for_smoke')}`",
        f"- network/download expected 0; offline env applied",
        f"- query cache hits/misses `{cache_report['query_hits']}/{cache_report['query_misses']}`",
        f"- document cache hits/misses `{cache_report['document_hits']}/{cache_report['document_misses']}`",
        "",
        "## Eligibility",
        "",
        f"All {N_DEVELOPMENT_FAMILIES} development families had authored pool 8 and eligible pool 8.",
        "",
        "## Candidate-stage metrics (MATCH n=12)",
        "",
        f"- A recall@5: {candidate['A_true_duplicate_candidate_recall_at_5']} ({candidate['A_hits']}/12)",
        f"- B recall@5: {candidate['B_bm25_candidate_recall_at_5']} ({candidate['B_hits']}/12)",
        f"- C recall@5: {candidate['C_qwen_candidate_recall_at_5']} ({candidate['C_hits']}/12)",
        f"- D inspected-set recall@5: {candidate['D_hybrid_inspected_set_candidate_recall_at_5']} ({candidate['D_hits']}/12)",
        f"- Qwen-only reserved total: {candidate['qwen_only_reserved_total']}",
        f"- families where Qwen adds gold to inspected set: {candidate['families_where_qwen_adds_gold_to_inspected_set']}",
        f"- candidate-stage semantic rescue opportunities: {candidate['candidate_stage_semantic_rescue_opportunities']}",
        f"- inspected set size mean/max: {candidate['inspected_set_size_mean']}/{candidate['inspected_set_size_max']}",
        "",
        "Candidate-stage inclusion is not an end-to-end rescue unless the verifier also accepts.",
        "",
        "## End-to-end metrics",
        "",
    ]
    for code in SYSTEMS:
        metrics = e2e[code]
        lines.extend(
            [
                f"### {code} {SYSTEM_NAMES[code]}",
                "",
                f"- true accepts: {metrics['true_accepts']}",
                f"- false accepts: {metrics['false_accepts']}",
                f"- dangerous false accepts: {metrics['dangerous_false_accepts']}",
                f"- false_rejects_frozen_definition: {metrics['false_rejects']}",
                f"- match_abstains: {metrics['match_abstains']}",
                f"- nomatch_abstains: {metrics['nomatch_abstains']}",
                f"- accepts: {metrics['accepts']}",
                f"- accepted precision: {metrics['accepted_precision']} ({metrics['true_accepts']}/{metrics['accepts']})",
                f"- accepted recall: {metrics['accepted_recall']} ({metrics['true_accepts']}/{N_MATCH})",
                f"- F1: {metrics['f1']}",
                f"- coverage (legacy alias of accepted_recall; TP/MATCH): {metrics['coverage']}",
                f"- decision_coverage (ACCEPT/all families): {metrics['decision_coverage']} ({metrics['accepts']}/{N_DEVELOPMENT_FAMILIES})",
                f"- abstention rate: {metrics['abstention_rate']} ({metrics['abstains']}/{N_DEVELOPMENT_FAMILIES})",
                f"- inspected candidate count: {metrics['inspected_candidate_count']}",
                f"- contradiction count: {metrics['contradiction_count']}",
                f"- insufficient-evidence count: {metrics['insufficient_evidence_count']}",
                f"- acceptance paths: {metrics['acceptance_paths']}",
                "",
            ]
        )
    lines.extend(
        [
            "## D vs B",
            "",
            f"- net_true_accept_gain: {gate['net_true_accept_gain']}",
            f"- embedding_added_rescue_count: {incremental['embedding_added_rescue_count']}",
            f"- rescue HARD categories: {incremental['rescue_hard_semantic_categories']}",
            f"- embedding_added_harm_count: {incremental['embedding_added_harm_count']}",
            "",
        ]
    )
    if incremental["embedding_added_rescues"]:
        lines.append("Rescues:")
        lines.append("")
        for item in incremental["embedding_added_rescues"]:
            lines.append(
                f"- `{item['family_id']}` category `{item['category']}` "
                f"BM25 rank {item['bm25_gold_rank']} Qwen rank {item['qwen_gold_rank']} "
                f"path `{item['verifier_acceptance_path']}`"
            )
        lines.append("")
    else:
        lines.extend(["No embedding-added rescues.", ""])
    if incremental["embedding_added_harms"]:
        lines.append("Harms:")
        lines.append("")
        for item in incremental["embedding_added_harms"]:
            lines.append(f"- `{item['family_id']}` accepted `{item['accepted_record_id']}`")
        lines.append("")
    else:
        lines.extend(["No embedding-added harms.", ""])
    lines.extend(
        [
            "## Safety",
            "",
            f"- accepted material-attribute confusion: {safety['accepted_material_attribute_confusion_count']}",
            f"- relevant inspected hard conflicts correctly rejected: {safety['relevant_inspected_hard_conflicts_correctly_rejected']}",
            "",
        ]
    )
    if safety["inspected_dangerous_candidates"]:
        lines.append("Inspected dangerous-candidate verifier outcomes:")
        lines.append("")
        for item in safety["inspected_dangerous_candidates"]:
            lines.append(
                f"- `{item['family_id']}` `{item['record_id']}` `{item['verifier_state']}` action `{item['action']}`"
            )
        lines.append("")
    lines.extend(
        [
            "## Easy-MATCH regression",
            "",
            f"- B true accepts: {easy['B_true_accepts']}",
            f"- D true accepts: {easy['D_true_accepts']}",
            f"- lost families: {easy['lost_families']}",
            f"- no regression: {easy['no_easy_match_regression']}",
            "",
            "## Development gate",
            "",
            "| clause | required | observed | result |",
            "|---|---|---|---|",
        ]
    )
    for item in gate["clauses"]:
        lines.append(
            f"| {item['clause']} | {item['required']} | {item['observed']} | {item['result']} |"
        )
    lines.extend(
        [
            "",
            f"**Gate verdict:** `{gate['verdict']}`",
            "",
            "Final was not parsed, encoded, ranked, or scored.",
            "",
            "## Latency (diagnostic only)",
            "",
            f"- model load seconds: {latency.get('model_load_seconds')}",
            f"- embedding encode seconds: {latency.get('encode_seconds')}",
            f"- A ranking+walk seconds: {latency.get('A')}",
            f"- B ranking+walk seconds: {latency.get('B')}",
            f"- C ranking+walk seconds: {latency.get('C')}",
            f"- D P6+walk seconds: {latency.get('D')}",
            "",
            "## Replay",
            "",
            f"- replay matched: {replay.get('matched')}",
            f"- replay model loaded: {replay.get('model_loaded')}",
            "",
        ]
    )
    return "\n".join(lines) + "\n"


def run(*, replay_only: bool = False) -> dict[str, Any]:
    started_at = _now()
    freeze = verify_frozen_layers()
    env = apply_offline_env()
    snapshot = str(pinned_qwen_snapshot())
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    cache_before = {str(path.relative_to(hf_hub)) for path in hf_hub.rglob("*") if path.is_file()}
    cache = VectorCache(EVALUATION_DIR / "vector_cache")
    smoke, backend, smoke_load_s, smoke_encode_s = contract_smoke()
    cache.store_vector(SMOKE_TEXT, smoke["query_vector"], role=ROLE_QUERY)
    cache.store_vector(SMOKE_TEXT, smoke["document_vector"], role=ROLE_DOCUMENT)
    encoder = CachedEncoder(cache, allow_model_load=not replay_only)
    encoder.backend = backend
    encoder.stats.model_loaded = True
    encoder.stats.model_load_seconds = smoke_load_s
    encoder.stats.encode_seconds = smoke_encode_s
    runtime, gold = load_development()
    rows, aux = score_families(runtime, gold, encoder)
    cache_after = {str(path.relative_to(hf_hub)) for path in hf_hub.rglob("*") if path.is_file()}
    new_hf_files = sorted(cache_after - cache_before)
    cache_report = {
        "query_hits": encoder.stats.query_hits,
        "query_misses": encoder.stats.query_misses,
        "document_hits": encoder.stats.document_hits,
        "document_misses": encoder.stats.document_misses,
        "model_loaded": encoder.stats.model_loaded,
        "new_hf_cache_files": new_hf_files,
        "network_download": 0 if not new_hf_files else len(new_hf_files),
    }
    candidate = candidate_metrics(rows)
    e2e = {code: system_end_to_end(rows, system=code) for code in SYSTEMS}
    incremental = embedding_added_analysis(rows)
    safety = safety_analysis(rows, system="D")
    easy = easy_match_regression(rows)
    gate = evaluate_gate(e2e, incremental, safety, easy)
    latency = {
        **aux["latency_seconds"],
        "model_load_seconds": encoder.stats.model_load_seconds,
        "encode_seconds": encoder.stats.encode_seconds,
    }

    replay_encoder = CachedEncoder(cache, allow_model_load=False)
    replay_rows, _ = score_families(runtime, gold, replay_encoder)
    replay_e2e = {code: system_end_to_end(replay_rows, system=code) for code in SYSTEMS}
    replay_gate = evaluate_gate(
        replay_e2e,
        embedding_added_analysis(replay_rows),
        safety_analysis(replay_rows, system="D"),
        easy_match_regression(replay_rows),
    )
    replay = {
        "matched": comparable_payload(rows) == comparable_payload(replay_rows)
        and gate["verdict"] == replay_gate["verdict"]
        and e2e == replay_e2e,
        "model_loaded": replay_encoder.stats.model_loaded,
        "query_hits": replay_encoder.stats.query_hits,
        "query_misses": replay_encoder.stats.query_misses,
        "document_hits": replay_encoder.stats.document_hits,
        "document_misses": replay_encoder.stats.document_misses,
        "verdict": replay_gate["verdict"],
    }

    rankings = []
    decisions = []
    for row in rows:
        rankings.append(
            {
                "family_id": row["family_id"],
                "eligible_ids": row["eligible_ids"],
                "A_ranked_ids": row["systems"]["A"]["ranked_ids"],
                "B_ranked_ids": row["systems"]["B"]["ranked_ids"],
                "C_ranked_ids": row["systems"]["C"]["ranked_ids"],
                "D_inspected_ids": row["systems"]["D"]["inspected_ids"],
                "D_qwen_only_reserved": row["systems"]["D"]["qwen_only_reserved"],
            }
        )
        decisions.append(
            {
                "family_id": row["family_id"],
                "label": row["label"],
                "category": row["category"],
                "gold_duplicate_record_id": row["gold_duplicate_record_id"],
                "systems": {
                    code: {
                        "ranked_ids": row["systems"][code]["ranked_ids"][:5],
                        "inspected_ids": row["systems"][code]["inspected_ids"],
                        "per_candidate": row["systems"][code]["per_candidate"],
                        "accepted_record_id": row["systems"][code]["accepted_record_id"],
                        "family_decision": row["systems"][code]["family_decision"],
                        "inspections": row["systems"][code]["inspections"],
                        "acceptance_path": row["systems"][code]["acceptance_path"],
                    }
                    for code in SYSTEMS
                },
            }
        )
    metrics_payload = {
        "candidate": candidate,
        "end_to_end": e2e,
        "incremental": incremental,
        "safety": safety,
        "easy_match": easy,
        "latency": latency,
        "eligibility": aux["eligibility"],
        "n_match": N_MATCH,
        "n_nomatch": N_NOMATCH,
    }
    gate_payload = gate
    docs_dir = EXPERIMENT_DIR.parents[3] / "docs" / "embeddings" / "hybrid" / "verified_semantic_deduplication"
    artifact_paths = {
        "rankings": EVALUATION_DIR / "development_rankings.jsonl",
        "decisions": EVALUATION_DIR / "development_decisions.jsonl",
        "metrics": EVALUATION_DIR / "development_metrics.json",
        "gate": EVALUATION_DIR / "development_gate.json",
        "run_manifest": EVALUATION_DIR / "development_run_manifest.json",
        "development_md": docs_dir / "DEVELOPMENT.md",
    }
    write_jsonl(artifact_paths["rankings"], rankings)
    write_jsonl(artifact_paths["decisions"], decisions)
    write_json(artifact_paths["metrics"], metrics_payload)
    write_json(artifact_paths["gate"], gate_payload)
    artifact_paths["development_md"].write_text(
        render_development_md(
            freeze,
            smoke,
            cache_report,
            candidate,
            e2e,
            incremental,
            safety,
            easy,
            gate,
            latency,
            replay,
            snapshot,
        ),
        encoding="utf-8",
    )
    import platform

    try:
        import torch
        import transformers

        torch_v = torch.__version__
        transformers_v = transformers.__version__
    except Exception:
        torch_v = None
        transformers_v = None
    ended_at = _now()
    run_manifest = {
        "started_at": started_at,
        "ended_at": ended_at,
        "protocol_sha256": PROTOCOL_SHA256,
        "implementation_manifest_sha256": IMPLEMENTATION_MANIFEST_SHA256,
        "benchmark_manifest_sha256": BENCHMARK_MANIFEST_SHA256,
        "development_runtime_sha256": DEVELOPMENT_RUNTIME_SHA256,
        "development_gold_sha256": DEVELOPMENT_GOLD_SHA256,
        "final_runtime_sha256": FINAL_RUNTIME_SHA256,
        "final_gold_sha256": FINAL_GOLD_SHA256,
        "final_parsed": False,
        "final_encoded": False,
        "final_opened": False,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "instruction_sha256": INSTRUCTION_SHA256,
        "instruction": INSTRUCTION,
        "cache_namespace": CACHE_NAMESPACE,
        "offline_env": env,
        "hf_home": str(Path.home() / ".cache" / "huggingface"),
        "snapshot": snapshot,
        "representation": representation_spec(),
        "cache": cache_report,
        "replay": replay,
        "smoke": {
            **{key: value for key, value in smoke.items() if key not in {"text", "query_vector", "document_vector"}},
            "text_used": SMOKE_TEXT,
        },
        "verdict": gate["verdict"],
        "user_verdict": gate["user_verdict"],
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch_v,
            "transformers": transformers_v,
        },
        "head": freeze["head"],
        "result_status": gate["verdict"],
    }
    write_json(artifact_paths["run_manifest"], run_manifest)
    seal_lines = []
    hash_targets = [
        artifact_paths["rankings"],
        artifact_paths["decisions"],
        artifact_paths["metrics"],
        artifact_paths["gate"],
        artifact_paths["run_manifest"],
        artifact_paths["development_md"],
    ]
    for path in hash_targets:
        rel = path.relative_to(EXPERIMENT_DIR.parents[3]).as_posix()
        seal_lines.append(f"{sha256_file(path)}  {rel}")
    seal_path = EVALUATION_DIR / "DEVELOPMENT_RESULTS_SHA256.txt"
    seal_path.write_text("\n".join(seal_lines) + "\n", encoding="utf-8")
    freeze_after = verify_frozen_layers()
    return {
        "verdict": gate["verdict"],
        "user_verdict": gate["user_verdict"],
        "gate": gate,
        "cache": cache_report,
        "replay": replay,
        "freeze": freeze_after,
        "new_hf_cache_files": new_hf_files,
        "seal": str(seal_path),
        "smoke": smoke,
        "e2e": e2e,
        "incremental": incremental,
        "easy": easy,
        "safety": safety,
        "candidate": candidate,
        "latency": latency,
    }


if __name__ == "__main__":
    payload = run(replay_only="--replay-only" in sys.argv)
    print(canonical_json({"verdict": payload["verdict"], "user_verdict": payload["user_verdict"], "replay": payload["replay"]}))
