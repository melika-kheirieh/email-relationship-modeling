#!/usr/bin/env python3
"""Neutral toy encode for embedding Docker/portability checks.

Does not read v1 final, v2 model_screen, v3 confirmation, the lockbox,
public calibration, or production email fixtures. Not a scientific run.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODELS_PATH = (
    ROOT
    / "experiments"
    / "embeddings"
    / "semantic_decision"
    / "02_encoder_comparison"
    / "models.json"
)
INSTRUCTION_PATH = (
    ROOT
    / "experiments"
    / "embeddings"
    / "semantic_decision"
    / "02_encoder_comparison"
    / "qwen_instruction.txt"
)
TOY_TEXT = "Portable embedding runtime smoke test."
DEFAULT_KEYS = ("e5_small", "e5_base", "qwen3_06b")
FORBIDDEN_PATH_MARKERS = (
    "final_diagnostic",
    "model_screen",
    "confirmation.jsonl",
    "lockbox",
    "data/reference",
    "data/input",
)

SCIENCE_NOTE = (
    "This smoke is a runtime/portability check. It is not a first screen, "
    "first confirmation, or fresh held-out evaluation."
)


def _die(message: str, code: int = 2) -> None:
    print(message, file=sys.stderr)
    raise SystemExit(code)


def _rss_mb() -> float | None:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if usage <= 0:
        return None
    # Linux reports kilobytes; macOS reports bytes.
    if sys.platform == "darwin":
        return usage / (1024 * 1024)
    return usage / 1024


def _format_text(text: str, spec: dict[str, Any], instruction: str) -> str:
    kind = spec["format_kind"]
    if kind == "e5_query_prefix":
        prefix = spec.get("prefix") or ""
        if not prefix:
            raise ValueError("E5 spec missing prefix")
        if text.startswith(prefix):
            raise ValueError("toy text already contains the E5 prefix")
        return f"{prefix}{text}"
    if kind == "qwen_instruct_query":
        if text.startswith("Instruct:"):
            raise ValueError("toy text already contains the Instruct prefix")
        return f"Instruct: {instruction}\nQuery:{text}"
    raise ValueError(f"unsupported format_kind: {kind}")


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def _last_token_pool(torch, last_hidden_states, attention_mask):
    left_padding = bool(attention_mask[:, -1].sum().item() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


def _encode_one(key: str, spec: dict[str, Any], instruction: str) -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    formatted = _format_text(TOY_TEXT, spec, instruction)
    tokenizer = AutoTokenizer.from_pretrained(
        spec["model_id"],
        revision=spec["tokenizer_revision"],
        use_fast=True,
        padding_side=spec["tokenizer_padding_side"],
        trust_remote_code=False,
    )
    if getattr(tokenizer, "padding_side", None) != spec["tokenizer_padding_side"]:
        tokenizer.padding_side = spec["tokenizer_padding_side"]
    model = AutoModel.from_pretrained(
        spec["model_id"],
        revision=spec["model_revision"],
        trust_remote_code=False,
    )
    model.to(torch.device("cpu"))
    model.eval()

    encoded = tokenizer(
        formatted,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=True,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    token_count = int(encoded["input_ids"].shape[-1])
    max_len = int(spec["max_input_length"])
    truncated = token_count > max_len
    if truncated:
        raise RuntimeError(
            f"{key}: token_count {token_count} exceeds max_input_length {max_len}"
        )

    with torch.inference_mode():
        outputs = model(**encoded)
        hidden = outputs.last_hidden_state
        pooling = spec["pooling_strategy"]
        if pooling == "mean":
            embedding = _mean_pool(hidden, encoded["attention_mask"])
        elif pooling == "last_token":
            embedding = _last_token_pool(torch, hidden, encoded["attention_mask"])
        else:
            raise ValueError(f"unsupported pooling_strategy: {pooling}")
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
        vector = embedding.detach().cpu().tolist()[0]

    dim = len(vector)
    expected = int(spec["expected_dimension"])
    if dim != expected:
        raise RuntimeError(f"{key}: dimension {dim} != expected {expected}")
    if any(not (x == x) or x in (float("inf"), float("-inf")) for x in vector):
        raise RuntimeError(f"{key}: non-finite embedding values")
    import math

    l2 = math.sqrt(sum(x * x for x in vector))
    hidden_size = int(getattr(model.config, "hidden_size"))
    result = {
        "model_key": key,
        "model_id": spec["model_id"],
        "model_revision": spec["model_revision"],
        "tokenizer_revision": spec["tokenizer_revision"],
        "device": "cpu",
        "trust_remote_code": False,
        "dimension": dim,
        "hidden_size": hidden_size,
        "l2_norm": l2,
        "token_count": token_count,
        "max_input_length": max_len,
        "truncated": truncated,
        "finite": True,
        "peak_rss_mb_after_model": _rss_mb(),
    }
    del model, tokenizer, encoded, outputs, hidden, embedding
    gc.collect()
    return result


def _runtime_inventory() -> dict[str, Any]:
    import numpy
    import torch
    import transformers

    try:
        import sklearn
        sklearn_version = sklearn.__version__
    except Exception:
        sklearn_version = None
    try:
        import tokenizers

        tokenizers_version = tokenizers.__version__
    except Exception:
        tokenizers_version = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "transformers": transformers.__version__,
        "tokenizers": tokenizers_version,
        "numpy": numpy.__version__,
        "sklearn": sklearn_version,
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
    }


def _assert_not_scientific_invocation(argv: list[str]) -> None:
    joined = " ".join(argv).lower()
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker in joined:
            _die(f"refusing scientific/evaluation path in argv: {marker}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    _assert_not_scientific_invocation(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_KEYS),
        help="comma-separated keys from experiments/embeddings/semantic_decision/02_encoder_comparison/models.json",
    )
    args = parser.parse_args(argv[1:])
    if not MODELS_PATH.is_file() or not INSTRUCTION_PATH.is_file():
        _die("missing frozen v2 model config or Qwen instruction")
    catalog = json.loads(MODELS_PATH.read_text(encoding="utf-8"))
    instruction = INSTRUCTION_PATH.read_text(encoding="utf-8").strip()
    keys = tuple(part.strip() for part in args.models.split(",") if part.strip())
    unknown = [key for key in keys if key not in catalog["candidates"]]
    if unknown:
        _die(f"unknown model keys: {unknown}")

    inventory = _runtime_inventory()
    if inventory["torch_cuda_available"]:
        _die("smoke requires CPU-only torch")
    reports = []
    for key in keys:
        spec = catalog["candidates"][key]
        print(f"loading {key} {spec['model_id']}@{spec['model_revision'][:12]}", file=sys.stderr)
        reports.append(_encode_one(key, spec, instruction))

    payload = {
        "status": "PASS",
        "science_note": SCIENCE_NOTE,
        "toy_text": TOY_TEXT,
        "runtime": inventory,
        "peak_rss_mb": _rss_mb(),
        "models": reports,
    }
    json.dump(payload, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
