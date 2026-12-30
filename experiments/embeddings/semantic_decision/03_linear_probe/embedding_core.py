"""Pure-stdlib core for the embedding-v3 logistic-probe experiment.

No torch import. Confirmation is sealed and unavailable to training/CV.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

try:  # pragma: no cover
    from .policy import (
        ACTS,
        CONFIRMATION_ENCODE_AUTHORISED,
        CONFIRMATION_ROLE,
        CONFIRMATION_STATUS,
        DEVELOPMENT_FIT_AUTHORISED,
        DEVELOPMENT_ROLE,
        DEVELOPMENT_STATUS,
        FINAL_CONFIRMATION_EXISTS,
        PROTOCOL_REVISION,
        PROTOCOL_STATUS,
        QWEN_INSTRUCTION,
    )
except ImportError:  # pragma: no cover
    from policy import (
        ACTS,
        CONFIRMATION_ENCODE_AUTHORISED,
        CONFIRMATION_ROLE,
        CONFIRMATION_STATUS,
        DEVELOPMENT_FIT_AUTHORISED,
        DEVELOPMENT_ROLE,
        DEVELOPMENT_STATUS,
        FINAL_CONFIRMATION_EXISTS,
        PROTOCOL_REVISION,
        PROTOCOL_STATUS,
        QWEN_INSTRUCTION,
    )


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
MODELS_PATH = HERE / "models.json"
INSTRUCTION_PATH = HERE / "qwen_instruction.txt"
POLICY_PATH = HERE / "policy.py"
CLASSIFIER_PATH = HERE / "classifier.py"
REPRESENTATION_PATH = HERE / "representation.py"
FOLDS_PATH = HERE / "data" / "folds.json"
CV_PATH = HERE / "cv.py"
FREEZE_MANIFEST_PATH = HERE / "freeze_manifest.json"
INFERENCE_ARTIFACT_NAMES = (
    "oof_predictions.jsonl",
    "selected_C.json",
    "thresholds.json",
    "ready_for_confirmation.json",
)
V1_FINAL = ROOT / "experiments" / "embedding" / "v1" / "data" / "final_diagnostic.jsonl"
LOCKBOX_DIR = ROOT / "tests" / "fixtures" / "adversarial" / "lockbox"
V2_DIR = ROOT / "experiments" / "embedding" / "v2"

FORBIDDEN_PATH_MARKERS = (
    "final_diagnostic.jsonl",
    "lockbox",
    "LOCKBOX_SHA256",
    "public_calibration",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    refuse_forbidden_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_json(dict(payload)) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    refuse_forbidden_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(_canonical_json(dict(row)) + "\n")


def refuse_forbidden_path(path: Path) -> Path:
    rendered = str(path.resolve())
    for marker in FORBIDDEN_PATH_MARKERS:
        if marker in rendered:
            raise ValueError(f"refusing forbidden path containing {marker}")
    resolved = path.resolve()
    if V1_FINAL.exists() and resolved == V1_FINAL.resolve():
        raise ValueError("v3 must not write or use the v1 final diagnostic")
    if LOCKBOX_DIR.exists() and (resolved == LOCKBOX_DIR.resolve() or LOCKBOX_DIR.resolve() in resolved.parents):
        raise ValueError("v3 must not use the adversarial lockbox")
    return resolved


def load_qwen_instruction() -> str:
    text = INSTRUCTION_PATH.read_text(encoding="utf-8").strip()
    if text != QWEN_INSTRUCTION:
        raise ValueError("qwen_instruction.txt does not match the frozen instruction")
    return text


def act_state(row: Mapping[str, Any], act: str) -> str:
    states = row.get("act_states") or {}
    if act in states:
        return str(states[act])
    if act in (row.get("expected_acts") or []):
        return "POSITIVE"
    if act in (row.get("forbidden_acts") or []):
        return "NEGATIVE"
    if act in (row.get("ambiguous_acts") or []):
        return "AMBIGUOUS"
    raise ValueError(f"{row.get('example_id')} missing act state for {act}")


def english_root_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    selected = []
    for row in rows:
        if row.get("is_translation_of") is not None:
            continue
        if row.get("language") not in {None, "en"}:
            raise ValueError(f"{row.get('scenario_family_id')} root is not English")
        selected.append(dict(row))
    return selected


def load_development_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    rows = load_jsonl(data_dir / "development.jsonl")
    if any(row.get("data_role") == CONFIRMATION_ROLE for row in rows):
        raise ValueError("development loader must not see confirmation rows")
    if any(row.get("data_role") == "model_screen" for row in rows):
        raise ValueError("opened v2 model_screen must be remapped to development, never held-out")
    refuse_confirmation_for_training(rows)
    return rows


def load_training_cv_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Rows available to OOF fitting. Confirmation is never loaded."""
    return load_development_rows(data_dir)


def load_confirmation_rows(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Schema/hash validation only. Must not be called from training/CV."""
    return load_jsonl(data_dir / "confirmation.jsonl")


def assert_no_confirmation_inference(here: Path = HERE) -> None:
    if (here / "runs" / "confirmation").exists():
        raise ValueError("confirmation run directory must not exist")
    freeze = load_json(FREEZE_MANIFEST_PATH)
    if freeze.get("confirmation_status") != CONFIRMATION_STATUS:
        raise ValueError("confirmation_status must remain SEALED_UNOPENED")
    if freeze.get("confirmation_encode_authorised") is not False:
        raise ValueError("confirmation encode must remain unauthorised")


def assert_no_v3_classifier_inference(here: Path = HERE) -> None:
    """Historical pre-fit guard. After the authorised development OOF fit,
    confirmation isolation is enforced by assert_no_confirmation_inference."""
    assert_no_confirmation_inference(here)


def refuse_confirmation_for_training(rows: Iterable[Mapping[str, Any]]) -> None:
    for row in rows:
        if row.get("data_role") == CONFIRMATION_ROLE:
            raise ValueError("confirmation rows are unavailable to training/CV")
        if row.get("v3_split") == "confirmation":
            raise ValueError("confirmation split is unavailable to training/CV")


def require_development_fit_authorised() -> None:
    if not DEVELOPMENT_FIT_AUTHORISED:
        raise ValueError("v3 logistic fit is not authorised yet; development_status is READY_FOR_OOF")


def require_confirmation_encode_authorised() -> None:
    if not CONFIRMATION_ENCODE_AUTHORISED:
        raise ValueError("confirmation encode is not authorised")
    freeze = load_json(FREEZE_MANIFEST_PATH)
    if freeze.get("development_status") != "READY_FOR_CONFIRMATION":
        raise ValueError("confirmation encode is forbidden until READY_FOR_CONFIRMATION")
    if freeze.get("confirmation_status") == CONFIRMATION_STATUS:
        raise ValueError("confirmation remains SEALED_UNOPENED")


def freeze_payload() -> dict[str, Any]:
    try:  # pragma: no cover
        from .policy import (
            C_GRID,
            C_SELECTION_PRIMARY,
            C_SELECTION_TIEBREAK,
            CLASSIFIER_FAMILY,
            COLLAPSE_FAMILY_FRACTION,
            FOLD_COUNT,
            FOLD_RANDOM_STATE,
            FOLD_STRATUM_RULE,
            LOGISTIC_CLASS_WEIGHT,
            LOGISTIC_MAX_ITER,
            LOGISTIC_PENALTY,
            LOGISTIC_RANDOM_STATE,
            LOGISTIC_SOLVER,
            MAX_DEFINITE_FP_FAMILIES_FOR_READY,
            MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY,
            MIN_ACTS_PRECISION_GE_0_50_FOR_READY,
            MIN_ACTS_WITH_TP_AND_TN_FOR_READY,
            MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY,
            MIN_USEFUL_RECOVERY_ACTS_FOR_READY,
            MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY,
            MODEL_ID,
            MODEL_REVISION,
            ONE_GLOBAL_C,
            PER_ACT_THRESHOLDS,
            PREFERRED_PRECISION_FLOOR,
            READY_FOR_CONFIRMATION_RULES_PROSE,
            SCIENTIFIC_QUESTION,
            STANDARDIZE_EMBEDDINGS,
            THRESHOLD_GRID,
            TOKENIZER_REVISION,
        )
    except ImportError:  # pragma: no cover
        from policy import (
            C_GRID,
            C_SELECTION_PRIMARY,
            C_SELECTION_TIEBREAK,
            CLASSIFIER_FAMILY,
            COLLAPSE_FAMILY_FRACTION,
            FOLD_COUNT,
            FOLD_RANDOM_STATE,
            FOLD_STRATUM_RULE,
            LOGISTIC_CLASS_WEIGHT,
            LOGISTIC_MAX_ITER,
            LOGISTIC_PENALTY,
            LOGISTIC_RANDOM_STATE,
            LOGISTIC_SOLVER,
            MAX_DEFINITE_FP_FAMILIES_FOR_READY,
            MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY,
            MIN_ACTS_PRECISION_GE_0_50_FOR_READY,
            MIN_ACTS_WITH_TP_AND_TN_FOR_READY,
            MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY,
            MIN_USEFUL_RECOVERY_ACTS_FOR_READY,
            MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY,
            MODEL_ID,
            MODEL_REVISION,
            ONE_GLOBAL_C,
            PER_ACT_THRESHOLDS,
            PREFERRED_PRECISION_FLOOR,
            READY_FOR_CONFIRMATION_RULES_PROSE,
            SCIENTIFIC_QUESTION,
            STANDARDIZE_EMBEDDINGS,
            THRESHOLD_GRID,
            TOKENIZER_REVISION,
        )

    return {
        "protocol_status": PROTOCOL_STATUS,
        "protocol_revision": PROTOCOL_REVISION,
        "scientific_question": SCIENTIFIC_QUESTION,
        "development_status": DEVELOPMENT_STATUS,
        "confirmation_status": CONFIRMATION_STATUS,
        "final_confirmation_exists": FINAL_CONFIRMATION_EXISTS,
        "development_fit_authorised": DEVELOPMENT_FIT_AUTHORISED,
        "confirmation_encode_authorised": CONFIRMATION_ENCODE_AUTHORISED,
        "v2_model_screen_is_holdout": False,
        "acts": list(ACTS),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": TOKENIZER_REVISION,
        "qwen_instruction": load_qwen_instruction(),
        "classifier_family": CLASSIFIER_FAMILY,
        "c_grid": list(C_GRID),
        "one_global_c": ONE_GLOBAL_C,
        "per_act_thresholds": PER_ACT_THRESHOLDS,
        "logistic": {
            "penalty": LOGISTIC_PENALTY,
            "solver": LOGISTIC_SOLVER,
            "class_weight": LOGISTIC_CLASS_WEIGHT,
            "max_iter": LOGISTIC_MAX_ITER,
            "random_state": LOGISTIC_RANDOM_STATE,
            "standardize_embeddings": STANDARDIZE_EMBEDDINGS,
        },
        "fold_count": FOLD_COUNT,
        "fold_random_state": FOLD_RANDOM_STATE,
        "fold_stratum_rule": FOLD_STRATUM_RULE,
        "threshold_grid": list(THRESHOLD_GRID),
        "c_selection_primary": C_SELECTION_PRIMARY,
        "c_selection_tiebreak": list(C_SELECTION_TIEBREAK),
        "preferred_precision_floor": PREFERRED_PRECISION_FLOOR,
        "ready_for_confirmation_rules": READY_FOR_CONFIRMATION_RULES_PROSE,
        "ready_numeric_gates": {
            "min_useful_recovery_acts": MIN_USEFUL_RECOVERY_ACTS_FOR_READY,
            "min_useful_recovery_families": MIN_USEFUL_RECOVERY_FAMILIES_FOR_READY,
            "min_request_genuine_recoveries": MIN_REQUEST_GENUINE_OOF_RECOVERIES_FOR_READY,
            "max_definite_fp_families": MAX_DEFINITE_FP_FAMILIES_FOR_READY,
            "max_definite_fp_family_fraction": MAX_DEFINITE_FP_FAMILY_FRACTION_FOR_READY,
            "min_acts_precision_ge_0_50": MIN_ACTS_PRECISION_GE_0_50_FOR_READY,
            "min_acts_with_tp_and_tn": MIN_ACTS_WITH_TP_AND_TN_FOR_READY,
            "collapse_family_fraction": COLLAPSE_FAMILY_FRACTION,
        },
        "file_hashes": {
            "policy.py": sha256_file(POLICY_PATH),
            "classifier.py": sha256_file(CLASSIFIER_PATH),
            "representation.py": sha256_file(REPRESENTATION_PATH),
            "folds.py": sha256_file(HERE / "folds.py"),
            "cv.py": sha256_file(CV_PATH),
            "qwen_instruction.txt": sha256_file(INSTRUCTION_PATH),
            "models.json": sha256_file(MODELS_PATH),
        },
    }


def config_hash() -> str:
    return sha256_text(_canonical_json(freeze_payload()))
