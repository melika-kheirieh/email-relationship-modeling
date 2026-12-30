"""Pure-stdlib core for the embedding-v2 screening experiment.

No torch, no transformers, no production pipeline imports. The v1 final
diagnostic and the adversarial lockbox are hard-refused.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

try:  # pragma: no cover
    from .policy import (
        ACTS,
        ACTIVE_ROLES,
        ADAPTIVE_QUARANTINE_FAMILIES,
        APPROVAL_MODEL_SCREEN_EVIDENCE,
        DIAGNOSTIC_CONTROLS,
        FINAL_CONFIRMATION_EXISTS,
        HARD_EMPTY_PREDICTION_CONTROLS,
        INFERENCE_PHASES,
        LANGUAGE_CONSISTENCY_IS_PROMISING_GATE,
        LANGUAGE_CONSISTENCY_ROLE,
        LANGUAGE_POLICY,
        MODEL_SCREEN_ROLE,
        MODEL_SCREEN_STATUS,
        PRE_REDESIGN_ENCODE_CONFIG_HASH,
        PRECISION_FLOOR_FOR_DEFENSIBLE,
        PROTOCOL_REVISION,
        PROTOCOL_STATUS,
        SUPERSEDED_FREEZE_CONFIG_HASH,
        THRESHOLD_DEV_ROLE,
        THRESHOLD_GRID,
        THRESHOLD_GRID_GENERATION_RULE,
    )
except ImportError:  # pragma: no cover
    from policy import (
        ACTS,
        ACTIVE_ROLES,
        ADAPTIVE_QUARANTINE_FAMILIES,
        APPROVAL_MODEL_SCREEN_EVIDENCE,
        DIAGNOSTIC_CONTROLS,
        FINAL_CONFIRMATION_EXISTS,
        HARD_EMPTY_PREDICTION_CONTROLS,
        INFERENCE_PHASES,
        LANGUAGE_CONSISTENCY_IS_PROMISING_GATE,
        LANGUAGE_CONSISTENCY_ROLE,
        LANGUAGE_POLICY,
        MODEL_SCREEN_ROLE,
        MODEL_SCREEN_STATUS,
        PRE_REDESIGN_ENCODE_CONFIG_HASH,
        PRECISION_FLOOR_FOR_DEFENSIBLE,
        PROTOCOL_REVISION,
        PROTOCOL_STATUS,
        SUPERSEDED_FREEZE_CONFIG_HASH,
        THRESHOLD_DEV_ROLE,
        THRESHOLD_GRID,
        THRESHOLD_GRID_GENERATION_RULE,
    )


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MODELS_PATH = HERE / "models.json"
QWEN_INSTRUCTION_PATH = HERE / "qwen_instruction.txt"
POLICY_PATH = HERE / "policy.py"
CLASSIFIER_PATH = HERE / "classifier.py"
REPRESENTATION_PATH = HERE / "representation.py"
SELECTION_PATH = HERE / "policy.py"
FREEZE_MANIFEST_PATH = HERE / "freeze_manifest.json"
V1_FINAL_DIAGNOSTIC = ROOT / "experiments" / "embedding" / "v1" / "data" / "final_diagnostic.jsonl"
LOCKBOX_DIR = ROOT / "tests" / "fixtures" / "adversarial" / "lockbox"
PRE_REDESIGN_ENCODE_ROOT = HERE / "runs" / "encode"
POST_REDESIGN_RUNS_ROOT = HERE / "runs" / "post_redesign"
FIT_DEV_ENCODE_ROOT = POST_REDESIGN_RUNS_ROOT / "fit_dev" / "encode"
FIT_DEV_CLASSIFIER_ROOT = POST_REDESIGN_RUNS_ROOT / "fit_dev" / "classifier"
FIT_DEV_REPRESENTATION_ROOT = POST_REDESIGN_RUNS_ROOT / "fit_dev" / "representation"
MODEL_SCREEN_ENCODE_ROOT = POST_REDESIGN_RUNS_ROOT / "model_screen" / "encode"
MODEL_SCREEN_CLASSIFIER_ROOT = POST_REDESIGN_RUNS_ROOT / "model_screen" / "classifier"
PHASE_FIT_DEV = "fit_dev"
PHASE_MODEL_SCREEN = "model_screen"

# Canonical pre-inference protocol freeze. Phase A encodes must carry this hash.
# A later numerical cosine amendment may change live config_hash() via classifier.py;
# that does not invalidate Phase A encodes or rewrite freeze_manifest.json.
ORIGINAL_PRE_INFERENCE_CONFIG_HASH = (
    "d301fbeb9f0105ab9953a2a02d6c820e8a4fa4e1c95654012b9f3b92dfeb4051"
)

FORBIDDEN_PATH_MARKERS = (
    "final_diagnostic.jsonl",
    "lockbox",
    "LOCKBOX_SHA256",
)

ALLOWED_ROLES = ACTIVE_ROLES
SCREENING_ROLES = ACTIVE_ROLES
FIT_ROLES = ("prototype",)
FIT_DEV_ROLES = ("prototype", "threshold_dev")
THRESHOLD_SELECTION_ROLES = ("prototype", "threshold_dev")
MODEL_SELECTION_ROLES = ("prototype", "model_screen")
MODEL_SCREEN_ENCODE_ROLES = ("model_screen",)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def refuse_forbidden_path(path: Path | str) -> Path:
    resolved = Path(path).resolve()
    rendered = str(resolved)
    if resolved == V1_FINAL_DIAGNOSTIC.resolve() or rendered.endswith("final_diagnostic.jsonl"):
        raise ValueError("embedding-v2 must not read embedding-v1 final_diagnostic.jsonl")
    if "lockbox" in rendered.lower() or "LOCKBOX_SHA256" in rendered:
        raise ValueError("embedding-v2 must not use the adversarial lockbox")
    return resolved


def load_json(path: Path) -> Any:
    refuse_forbidden_path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def manifest_rows_from_jsonl(path: Path) -> list[dict[str, Any]]:
    refuse_forbidden_path(path)
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def refuse_legacy_active_files(data_dir: Path = DATA_DIR) -> None:
    if (data_dir / "development.jsonl").is_file():
        raise ValueError(
            "active v2 data must not contain development.jsonl; that role was split into "
            "threshold_dev and model_screen. Historical copy lives in historical_pre_redesign/"
        )
    if (data_dir / "final_diagnostic.jsonl").is_file():
        raise ValueError("v2 data directory must not contain final_diagnostic.jsonl")


def load_role_rows(
    data_dir: Path = DATA_DIR,
    roles: Iterable[str] = ALLOWED_ROLES,
) -> list[dict[str, Any]]:
    requested = tuple(roles)
    if "development" in requested:
        raise ValueError(
            "development is not an active embedding-v2 role after redesign; "
            "use threshold_dev or model_screen"
        )
    if any(role in {"final", "final_diagnostic"} for role in requested):
        raise ValueError("embedding-v2 has no final confirmation set")
    refuse_legacy_active_files(data_dir)
    rows: list[dict[str, Any]] = []
    for role in requested:
        if role not in ALLOWED_ROLES:
            raise ValueError(f"embedding-v2 screening allows only {ALLOWED_ROLES}, not {role}")
        role_path = data_dir / f"{role}.jsonl"
        file_rows = manifest_rows_from_jsonl(role_path)
        for row in file_rows:
            if row.get("data_role") != role:
                raise ValueError(
                    f"{role_path.name}: {row.get('example_id')} has data_role "
                    f"{row.get('data_role')} but was loaded as {role}"
                )
        rows.extend(file_rows)
    seen_families: dict[str, str] = {}
    for row in rows:
        family = str(row.get("scenario_family_id", ""))
        role = row.get("data_role")
        if family.startswith("FD"):
            raise ValueError(f"v1 final-diagnostic family leaked into v2: {family}")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"unsupported data_role {role}")
        if family in ADAPTIVE_QUARANTINE_FAMILIES and role in {"prototype", MODEL_SCREEN_ROLE}:
            raise ValueError(f"adaptive prior-failure family {family} cannot enter {role}")
        previous = seen_families.get(family)
        if previous and previous != role:
            raise ValueError(f"family {family} spans roles {previous} and {role}")
        seen_families[family] = str(role)
    return rows


def load_prototype_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    return load_role_rows(data_dir, roles=("prototype",))


def load_threshold_dev_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_role_rows(data_dir, roles=(THRESHOLD_DEV_ROLE,))
    if any(row["data_role"] == MODEL_SCREEN_ROLE for row in rows):
        raise ValueError("threshold selection must not load model_screen")
    return rows


def load_fit_dev_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Phase A/B: prototype + threshold_dev only. Must not load model_screen."""
    rows = load_role_rows(data_dir, roles=FIT_DEV_ROLES)
    if any(row["data_role"] == MODEL_SCREEN_ROLE for row in rows):
        raise ValueError("Phase A / fit_dev must not load model_screen")
    return rows


def load_model_screen_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_role_rows(data_dir, roles=(MODEL_SCREEN_ROLE,))
    if any(row["data_role"] == THRESHOLD_DEV_ROLE for row in rows):
        raise ValueError("model selection must not load threshold_dev as screen evidence")
    return rows


def frozen_threshold_path(model_key: str) -> Path:
    return FIT_DEV_CLASSIFIER_ROOT / model_key / "threshold.json"


def require_frozen_threshold_for_model_screen(model_key: str, threshold_file: Path | None = None) -> Path:
    path = Path(threshold_file) if threshold_file is not None else frozen_threshold_path(model_key)
    if not path.is_file():
        raise ValueError(
            f"model_screen requires a frozen per-model threshold at {path}; "
            "complete Phase B threshold selection first"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model_key") not in {None, model_key}:
        raise ValueError(f"threshold file model_key {payload.get('model_key')} does not match {model_key}")
    if "threshold" not in payload:
        raise ValueError(f"threshold file {path} is missing threshold")
    return path


def refuse_pre_redesign_output(path: Path) -> Path:
    resolved = Path(path).resolve()
    pre = PRE_REDESIGN_ENCODE_ROOT.resolve()
    if resolved == pre or pre in resolved.parents:
        raise ValueError(
            "refusing to write into the pre-redesign encode directory; "
            "use runs/post_redesign/"
        )
    return resolved


def original_protocol_config_hash() -> str:
    freeze = load_json(FREEZE_MANIFEST_PATH)
    digest = str(freeze["config_hash"])
    if digest != ORIGINAL_PRE_INFERENCE_CONFIG_HASH:
        raise ValueError("freeze_manifest.json config_hash is not the original pre-inference freeze")
    return digest


def refuse_historical_encode_report(report: Mapping[str, Any]) -> None:
    digest = report.get("config_hash")
    if digest == PRE_REDESIGN_ENCODE_CONFIG_HASH:
        raise ValueError("pre-redesign encode cannot satisfy the current freeze")
    original = original_protocol_config_hash()
    if digest and digest != original:
        raise ValueError("encode report config_hash does not match the original protocol freeze")


def load_qwen_instruction() -> str:
    text = QWEN_INSTRUCTION_PATH.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("Qwen instruction file is empty")
    return text


def load_model_specs() -> dict[str, Any]:
    payload = load_json(MODELS_PATH)
    instruction = load_qwen_instruction()
    candidates = payload["candidates"]
    qwen = candidates["qwen3_06b"]
    qwen["instruction"] = instruction
    return payload


def freeze_payload() -> dict[str, Any]:
    return {
        "protocol_status": PROTOCOL_STATUS,
        "protocol_revision": PROTOCOL_REVISION,
        "final_confirmation_exists": FINAL_CONFIRMATION_EXISTS,
        "model_screen_status": MODEL_SCREEN_STATUS,
        "supersedes": SUPERSEDED_FREEZE_CONFIG_HASH,
        "supersede_reason": (
            "Prospective annotation/control/multilingual-policy corrections identified "
            "before any post-redesign semantic inference."
        ),
        "models": load_json(MODELS_PATH),
        "qwen_instruction": load_qwen_instruction(),
        "data": {
            "prototype": sha256_file(DATA_DIR / "prototype.jsonl"),
            "threshold_dev": sha256_file(DATA_DIR / "threshold_dev.jsonl"),
            "model_screen": sha256_file(DATA_DIR / "model_screen.jsonl"),
            "scenario_families": sha256_file(DATA_DIR / "scenario_families.json"),
        },
        "file_hashes": {
            "models.json": sha256_file(MODELS_PATH),
            "qwen_instruction.txt": sha256_file(QWEN_INSTRUCTION_PATH),
            "policy.py": sha256_file(POLICY_PATH),
            "classifier.py": sha256_file(CLASSIFIER_PATH),
            "representation.py": sha256_file(REPRESENTATION_PATH),
        },
        "implementations": {
            "policy": sha256_file(POLICY_PATH),
            "classifier": sha256_file(CLASSIFIER_PATH),
            "representation": sha256_file(REPRESENTATION_PATH),
        },
        "scoring_formula": "mean_pos_family_centroid_cosine - mean_neg_family_centroid_cosine",
        "threshold_grid": list(THRESHOLD_GRID),
        "threshold_selection_policy": {
            "grid": list(THRESHOLD_GRID),
            "grid_generation_rule": THRESHOLD_GRID_GENERATION_RULE,
            "precision_floor_for_defensible": PRECISION_FLOOR_FOR_DEFENSIBLE,
            "roles": list(FIT_DEV_ROLES),
            "must_not_load": [MODEL_SCREEN_ROLE],
        },
        "language_policy": LANGUAGE_POLICY,
        "language_consistency_role": LANGUAGE_CONSISTENCY_ROLE,
        "language_consistency_is_promising_gate": LANGUAGE_CONSISTENCY_IS_PROMISING_GATE,
        "hard_empty_prediction_controls": dict(HARD_EMPTY_PREDICTION_CONTROLS),
        "diagnostic_controls": dict(DIAGNOSTIC_CONTROLS),
        "approval_model_screen_evidence": APPROVAL_MODEL_SCREEN_EVIDENCE,
        "inference_phases": INFERENCE_PHASES,
        "pre_redesign_encode_config_hash": PRE_REDESIGN_ENCODE_CONFIG_HASH,
        "pre_redesign_encodes_invalid_for_comparison": True,
        "historical_pre_redesign_encodes_cannot_satisfy_this_freeze": True,
        "no_threshold_selected_yet": True,
    }


def config_hash() -> str:
    return sha256_text(_canonical_json(freeze_payload()))


def write_freeze_manifest(path: Path = FREEZE_MANIFEST_PATH) -> dict[str, Any]:
    payload = freeze_payload()
    digest = sha256_text(_canonical_json(payload))
    if digest == PRE_REDESIGN_ENCODE_CONFIG_HASH:
        raise ValueError("post-redesign freeze hash must not equal the pre-redesign encode config hash")
    if digest == SUPERSEDED_FREEZE_CONFIG_HASH:
        raise ValueError("new freeze must not equal the superseded pre-final-audit freeze")
    manifest = {
        **payload,
        "config_hash": digest,
        "pre_redesign_config_hash_satisfies_this_freeze": False,
    }
    write_json(path, manifest)
    return manifest


def prefix_once(text: str, prefix: str) -> str:
    if text.startswith(prefix):
        raise ValueError("semantic input already contains the configured prefix")
    return f"{prefix}{text}"


def format_model_input(text: str, spec: Mapping[str, Any]) -> str:
    kind = spec["format_kind"]
    if kind == "e5_query_prefix":
        prefix = spec["prefix"]
        if not prefix:
            raise ValueError("E5 spec missing prefix")
        return prefix_once(text, prefix)
    if kind == "qwen_instruct_query":
        instruction = spec.get("instruction") or load_qwen_instruction()
        if text.startswith("Instruct:"):
            raise ValueError("Qwen input already contains the Instruct prefix")
        return f"Instruct: {instruction}\nQuery:{text}"
    raise ValueError(f"unsupported format_kind: {kind}")


@dataclass(frozen=True)
class EmbeddingConfig:
    model_key: str
    model_id: str
    model_revision: str
    tokenizer_revision: str
    format_kind: str
    prefix: str | None
    instruction: str | None
    pooling_strategy: str
    normalization_strategy: str
    max_input_length: int
    expected_dimension: int
    tokenizer_padding_side: str
    device: str = "cpu"
    backend: str = "transformers"
    batch_size: int = 4
    cache_namespace: str = "embedding_v2"
    text_field: str = "text"
    vector_dtype: str = "float32"
    tokenizer_truncation_policy: str = "reject-overlength"
    transformers_version: str | None = None
    torch_version: str | None = None
    python_version: str | None = None
    sentence_transformers_version: str | None = None

    def semantic_fingerprint(self) -> str:
        return sha256_text(_canonical_json(asdict(self)))

    def cache_key(self, text_sha256: str) -> str:
        return sha256_text(
            _canonical_json(
                {
                    "config": asdict(self),
                    "text_sha256": text_sha256,
                }
            )
        )

    def with_runtime_versions(
        self,
        *,
        transformers_version: str | None,
        torch_version: str | None,
        python_version: str | None,
        sentence_transformers_version: str | None = None,
    ) -> "EmbeddingConfig":
        payload = asdict(self)
        payload.update(
            {
                "transformers_version": transformers_version,
                "torch_version": torch_version,
                "python_version": python_version,
                "sentence_transformers_version": sentence_transformers_version,
            }
        )
        return EmbeddingConfig(**payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_spec(cls, model_key: str, spec: Mapping[str, Any], **runtime: Any) -> "EmbeddingConfig":
        return cls(
            model_key=model_key,
            model_id=spec["model_id"],
            model_revision=spec["model_revision"],
            tokenizer_revision=spec["tokenizer_revision"],
            format_kind=spec["format_kind"],
            prefix=spec.get("prefix"),
            instruction=spec.get("instruction"),
            pooling_strategy=spec["pooling_strategy"],
            normalization_strategy=spec["normalization_strategy"],
            max_input_length=int(spec["max_input_length"]),
            expected_dimension=int(spec["expected_dimension"]),
            tokenizer_padding_side=spec.get("tokenizer_padding_side") or "right",
            **runtime,
        )


def build_cache_key(config: EmbeddingConfig, formatted_text: str) -> tuple[str, str]:
    text_sha = sha256_text(formatted_text)
    return text_sha, config.cache_key(text_sha)


class LocalEmbeddingCache:
    def __init__(self, root: Path):
        self.root = root

    @classmethod
    def default(cls) -> "LocalEmbeddingCache":
        return cls(HERE / ".cache" / "embeddings")

    def path_for_key(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def load(self, key: str) -> dict[str, Any] | None:
        path = self.path_for_key(key)
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def store(self, key: str, payload: Mapping[str, Any]) -> Path:
        path = self.path_for_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_canonical_json(dict(payload)) + "\n", encoding="utf-8")
        return path


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    refuse_forbidden_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(_canonical_json(dict(row)) + "\n")


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    refuse_forbidden_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_json(dict(payload)) + "\n", encoding="utf-8")
