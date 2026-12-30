#!/usr/bin/env python3
"""Fit the final embedding-v3 confirmation candidate on all development rows.

Uses frozen C=1.0 and frozen per-act thresholds from the development-fit seal.
Does not encode, load, or score confirmation. Does not recompute C, thresholds,
OOF metrics, or READY_FOR_CONFIRMATION.
"""

from __future__ import annotations

import json
import math
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from classifier import labels_for_act, logistic_kwargs
from embedding_core import (
    ACTS,
    DATA_DIR,
    FREEZE_MANIFEST_PATH,
    act_state,
    config_hash,
    load_json,
    load_jsonl,
    load_training_cv_rows,
    refuse_confirmation_for_training,
    sha256_file,
    write_json,
)
from policy import (
    CONFIRMATION_ENCODE_AUTHORISED,
    CONFIRMATION_STATUS,
    EXPECTED_DIMENSION,
    LOGISTIC_MAX_ITER,
)

PRE_FIT_CONFIG_HASH = "91e133a6178ad5dcf7be3bb975227bccfb117f471a1240d535166bf54c08a33c"
PRE_FIT_FREEZE_FILE_SHA = "3b4f04e4357357ba7c0ccd61319b99220a40d7f619335c695bbffd0c763150ea"
DEVELOPMENT_SHA = "79287390cc23fbfeef3fe4e66e121ea429d8d93fbc323844da55ea5acc8dfc2d"
FOLDS_SHA = "9bca48792948193381323cfa05f830115fe6538cfed14017cee01cb6e25c96c2"
CONFIRMATION_SHA = "f316f96c8a7e49b1339e2cdfdbe914562da75e17daaf20ab938ae70f79131457"
QWEN_VECTORS_SHA = "fc36cf320d20eb560c548d3e781de391e6cfc4bfaac4ae5aa5d0693322bf7c13"
DEVELOPMENT_FIT_SEAL_SHA = "c2252fcf4583929bfb826466f6efce22a34d01d3386623a571998e3d9f0ba0db"
FROZEN_C = 1.0
FROZEN_THRESHOLDS = {
    "REQUEST": 0.55,
    "APPROVAL": 0.50,
    "FYI": 0.50,
    "APOLOGY": 0.50,
    "COMPLAINT": 0.55,
    "ESCALATION": 0.50,
    "SOCIAL": 0.50,
}

OUT = HERE / "final_candidate"
SKLEARN_DIR = OUT / "sklearn"
TRANSPARENT_DIR = OUT / "heads"
IMMUTABLE_AFTER_FIT = (
    HERE / "selected_C.json",
    HERE / "thresholds.json",
    HERE / "ready_for_confirmation.json",
    HERE / "freeze_manifest.development_fit.json",
    HERE / "freeze_manifest.json",
    DATA_DIR / "development.jsonl",
    DATA_DIR / "folds.json",
    DATA_DIR / "confirmation.jsonl",
    DATA_DIR / "historical_qwen_development_vectors.jsonl",
    HERE / "runs" / "development_oof" / "oof_predictions.jsonl",
)


def _stop(reason: str, **payload: Any) -> None:
    raise SystemExit(json.dumps({"status": "STOP", "reason": reason, **payload}, indent=2))


def snapshot_paths() -> dict[str, str]:
    return {str(path.relative_to(HERE.parent.parent.parent)): sha256_file(path) for path in IMMUTABLE_AFTER_FIT if path.is_file()}


def verify_provenance() -> dict[str, Any]:
    freeze = load_json(FREEZE_MANIFEST_PATH)
    seal = load_json(HERE / "freeze_manifest.development_fit.json")
    selected = load_json(HERE / "selected_C.json")
    thresholds = load_json(HERE / "thresholds.json")
    ready = load_json(HERE / "ready_for_confirmation.json")
    mismatches = []
    if config_hash() != PRE_FIT_CONFIG_HASH:
        mismatches.append("live config hash")
    if freeze.get("config_hash") != PRE_FIT_CONFIG_HASH:
        mismatches.append("manifest config hash")
    if sha256_file(FREEZE_MANIFEST_PATH) != PRE_FIT_FREEZE_FILE_SHA:
        mismatches.append("pre-fit freeze file")
    if sha256_file(HERE / "freeze_manifest.development_fit.json") != DEVELOPMENT_FIT_SEAL_SHA:
        mismatches.append("development-fit seal file")
    if sha256_file(DATA_DIR / "development.jsonl") != DEVELOPMENT_SHA:
        mismatches.append("development JSONL")
    if sha256_file(DATA_DIR / "folds.json") != FOLDS_SHA:
        mismatches.append("folds")
    if sha256_file(DATA_DIR / "confirmation.jsonl") != CONFIRMATION_SHA:
        mismatches.append("confirmation file integrity")
    if sha256_file(DATA_DIR / "historical_qwen_development_vectors.jsonl") != QWEN_VECTORS_SHA:
        mismatches.append("historical Qwen vectors")
    if freeze.get("confirmation_status") != CONFIRMATION_STATUS:
        mismatches.append("confirmation_status")
    if freeze.get("confirmation_encode_authorised") is not False or CONFIRMATION_ENCODE_AUTHORISED:
        mismatches.append("confirmation encode authorised")
    if seal.get("status") != "READY_FOR_CONFIRMATION":
        mismatches.append("development-fit status")
    if seal.get("selected_C") != FROZEN_C or selected.get("selected_C") != FROZEN_C or thresholds.get("C") != FROZEN_C:
        mismatches.append("selected C")
    if ready.get("status") != "READY_FOR_CONFIRMATION":
        mismatches.append("READY_FOR_CONFIRMATION file")
    live_thresholds = {act: thresholds["acts"][act]["threshold"] for act in ACTS}
    seal_thresholds = {act: seal["thresholds"][act]["threshold"] for act in ACTS}
    if live_thresholds != FROZEN_THRESHOLDS or seal_thresholds != FROZEN_THRESHOLDS:
        mismatches.append("frozen thresholds")
    if seal.get("confirmation_accessed") is not False:
        mismatches.append("confirmation_accessed")
    if mismatches:
        _stop("provenance mismatch", mismatches=mismatches)
    return {"freeze": freeze, "seal": seal, "before": snapshot_paths()}


def load_development_vectors() -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    development = load_training_cv_rows()
    refuse_confirmation_for_training(development)
    if any(row.get("data_role") == "confirmation" or row.get("v3_split") == "confirmation" for row in development):
        _stop("confirmation leaked into training loader")
    vectors = load_jsonl(DATA_DIR / "historical_qwen_development_vectors.jsonl")
    by_id = {item["example_id"]: item["vector"] for item in vectors}
    missing = [row["example_id"] for row in development if row["example_id"] not in by_id]
    if missing:
        _stop("missing development vectors", missing=missing[:5])
    if len(development) != 66:
        _stop("development is not the complete 66-family pool")
    return development, by_id


def fit_final_heads(development: list[dict[str, Any]], vectors_by_id: dict[str, list[float]]) -> dict[str, Any]:
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    kwargs = logistic_kwargs(FROZEN_C)
    if kwargs["C"] != FROZEN_C:
        _stop("logistic_kwargs mutated C")
    heads = {}
    for act in ACTS:
        labelled = labels_for_act(development, act)
        included_ids = [development[index]["example_id"] for index, _ in labelled]
        excluded_ids = [
            row["example_id"] for row in development if act_state(row, act) == "AMBIGUOUS"
        ]
        if set(included_ids) | set(excluded_ids) != {row["example_id"] for row in development}:
            _stop(f"{act} included/excluded ids do not cover development")
        y = [label for _, label in labelled]
        X = np.asarray([vectors_by_id[example_id] for example_id in included_ids], dtype=np.float64)
        if X.shape[1] != EXPECTED_DIMENSION:
            _stop(f"{act} unexpected coefficient dimension input {X.shape}")
        estimator = LogisticRegression(**kwargs)
        caught: list[str] = []
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(X, y)
            caught = [str(item.message) for item in recorded if issubclass(item.category, ConvergenceWarning)]
        n_iter = estimator.n_iter_
        n_iter_max = int(max(n_iter.tolist())) if hasattr(n_iter, "tolist") else int(n_iter)
        coef = np.asarray(estimator.coef_, dtype=np.float64).ravel()
        intercept = float(np.asarray(estimator.intercept_, dtype=np.float64).ravel()[0])
        train_scores = estimator.decision_function(X)
        train_proba = estimator.predict_proba(X)[:, list(estimator.classes_).index(1)]
        heads[act] = {
            "estimator": estimator,
            "coef": coef,
            "intercept": intercept,
            "classes": [int(value) for value in estimator.classes_],
            "n_iter_max": n_iter_max,
            "n_iter": n_iter.tolist() if hasattr(n_iter, "tolist") else int(n_iter),
            "convergence_warnings": caught,
            "converged": n_iter_max < LOGISTIC_MAX_ITER and not caught,
            "hit_max_iter": n_iter_max == LOGISTIC_MAX_ITER,
            "coefficient_dimension": int(coef.shape[0]),
            "coefficient_norm": float(np.linalg.norm(coef)),
            "finite_coef": bool(np.isfinite(coef).all()),
            "finite_intercept": math.isfinite(intercept),
            "finite_train_scores": bool(np.isfinite(train_scores).all() and np.isfinite(train_proba).all()),
            "train_positive": int(sum(y)),
            "train_negative": int(len(y) - sum(y)),
            "train_ambiguous_excluded": len(excluded_ids),
            "included_example_ids": included_ids,
            "excluded_ambiguous_example_ids": excluded_ids,
            "n_development_rows": len(development),
            "C": FROZEN_C,
            "threshold": FROZEN_THRESHOLDS[act],
            "kwargs": kwargs,
        }
    return heads


def persist_heads(heads: dict[str, Any], versions: dict[str, str]) -> dict[str, Any]:
    import numpy as np

    OUT.mkdir(parents=True, exist_ok=True)
    TRANSPARENT_DIR.mkdir(parents=True, exist_ok=True)
    SKLEARN_DIR.mkdir(parents=True, exist_ok=True)
    artifact_hashes = {}
    summaries = {}
    for act, payload in heads.items():
        spec = {
            "act": act,
            "C": FROZEN_C,
            "threshold": FROZEN_THRESHOLDS[act],
            "logistic": payload["kwargs"],
            "classes": payload["classes"],
            "intercept": payload["intercept"],
            "coef": [float(value) for value in payload["coef"]],
            "coefficient_dimension": payload["coefficient_dimension"],
            "coefficient_norm": payload["coefficient_norm"],
            "n_iter": payload["n_iter"],
            "n_iter_max": payload["n_iter_max"],
            "converged": payload["converged"],
            "hit_max_iter": payload["hit_max_iter"],
            "convergence_warnings": payload["convergence_warnings"],
            "finite_coef": payload["finite_coef"],
            "finite_intercept": payload["finite_intercept"],
            "finite_train_scores": payload["finite_train_scores"],
            "train_positive": payload["train_positive"],
            "train_negative": payload["train_negative"],
            "train_ambiguous_excluded": payload["train_ambiguous_excluded"],
            "included_example_ids": payload["included_example_ids"],
            "excluded_ambiguous_example_ids": payload["excluded_ambiguous_example_ids"],
            "n_development_rows": payload["n_development_rows"],
            "deserialization": {
                "primary": "transparent_json_coef_intercept",
                "binary_float64": f"heads/{act}.npz",
                "sklearn_pickle": f"sklearn/{act}.pkl",
                "sklearn_version_required": versions["sklearn"],
                "decision_score": "X @ coef + intercept",
                "positive_probability": "expit(decision_score)",
            },
        }
        json_path = TRANSPARENT_DIR / f"{act}.json"
        npz_path = TRANSPARENT_DIR / f"{act}.npz"
        pkl_path = SKLEARN_DIR / f"{act}.pkl"
        write_json(json_path, spec)
        np.savez_compressed(
            npz_path,
            coef=np.asarray(payload["coef"], dtype=np.float64),
            intercept=np.asarray([payload["intercept"]], dtype=np.float64),
            classes=np.asarray(payload["classes"], dtype=np.int64),
        )
        pkl_path.write_bytes(pickle.dumps(payload["estimator"], protocol=5))
        artifact_hashes[act] = {
            "json": sha256_file(json_path),
            "npz": sha256_file(npz_path),
            "sklearn_pickle": sha256_file(pkl_path),
        }
        summaries[act] = {
            "C": FROZEN_C,
            "threshold": FROZEN_THRESHOLDS[act],
            "train_positive": payload["train_positive"],
            "train_negative": payload["train_negative"],
            "train_ambiguous_excluded": payload["train_ambiguous_excluded"],
            "n_iter_max": payload["n_iter_max"],
            "converged": payload["converged"],
            "convergence_warnings": payload["convergence_warnings"],
            "coefficient_dimension": payload["coefficient_dimension"],
            "coefficient_norm": payload["coefficient_norm"],
            "intercept": payload["intercept"],
            "finite_coef": payload["finite_coef"],
            "finite_intercept": payload["finite_intercept"],
            "finite_train_scores": payload["finite_train_scores"],
            "n_included_example_ids": len(payload["included_example_ids"]),
            "artifacts": artifact_hashes[act],
        }
    catalog = {
        "n_heads": 7,
        "acts": list(ACTS),
        "C": FROZEN_C,
        "thresholds": dict(FROZEN_THRESHOLDS),
        "sklearn_version_required": versions["sklearn"],
        "heads": summaries,
        "artifact_hashes": artifact_hashes,
    }
    write_json(OUT / "heads.json", catalog)
    catalog["heads_catalog_sha256"] = sha256_file(OUT / "heads.json")
    return catalog


def assert_immutable(before: dict[str, str]) -> None:
    after = snapshot_paths()
    changed = [path for path, digest in before.items() if after.get(path) != digest]
    extra_missing = [path for path in after if path not in before]
    if changed:
        _stop("frozen development artifacts changed during final-candidate fit", changed=changed)
    if extra_missing:
        # newly created files under IMMUTABLE list that didn't exist are fine; hashes of existing must match
        pass


def main() -> None:
    provenance = verify_provenance()
    development, vectors = load_development_vectors()
    import numpy
    import sklearn

    versions = {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "numpy": numpy.__version__,
    }
    if versions["sklearn"] != "1.6.1":
        _stop("sklearn version is not the frozen 1.6.1 pin", got=versions["sklearn"])
    heads = fit_final_heads(development, vectors)
    catalog = persist_heads(heads, versions)
    assert_immutable(provenance["before"])
    after_thresholds = {act: load_json(HERE / "thresholds.json")["acts"][act]["threshold"] for act in ACTS}
    if after_thresholds != FROZEN_THRESHOLDS:
        _stop("thresholds changed")
    if load_json(HERE / "selected_C.json")["selected_C"] != FROZEN_C:
        _stop("selected C changed")
    if load_json(HERE / "ready_for_confirmation.json")["status"] != "READY_FOR_CONFIRMATION":
        _stop("READY_FOR_CONFIRMATION status changed")
    if sha256_file(HERE / "freeze_manifest.development_fit.json") != DEVELOPMENT_FIT_SEAL_SHA:
        _stop("development-fit seal rewritten")

    python_note = (
        "OOF fit and this final-candidate fit both used Python 3.13 in the "
        "experiment-local venv. Qwen vectors are frozen historical artefacts, so "
        "the logistic runtime is independent of the original embedding encode "
        "Python. sklearn 1.6.1 publishes cp313 wheels; lbfgs logistic regression "
        "is deterministic for this specification. Python 3.13 is recorded, not a "
        "scientific blocker, and was not changed to chase the embedding encode runtime."
    )
    seal = {
        "final_candidate_status": "FROZEN_FOR_CONFIRMATION",
        "pre_fit_v3_freeze_hash": PRE_FIT_CONFIG_HASH,
        "pre_fit_freeze_file_sha256": PRE_FIT_FREEZE_FILE_SHA,
        "development_fit_seal_hash": DEVELOPMENT_FIT_SEAL_SHA,
        "development_data_hash": DEVELOPMENT_SHA,
        "historical_qwen_vector_hash": QWEN_VECTORS_SHA,
        "selected_C": FROZEN_C,
        "thresholds": dict(FROZEN_THRESHOLDS),
        "logistic": {
            "penalty": "l2",
            "solver": "lbfgs",
            "class_weight": "balanced",
            "max_iter": 2000,
            "random_state": 0,
            "C": FROZEN_C,
            "standardize_embeddings": False,
        },
        "sklearn_version": versions["sklearn"],
        "sklearn_version_required_for_pickle_deserialization": versions["sklearn"],
        "numpy_version": versions["numpy"],
        "python_version": versions["python"],
        "python_runtime_note": python_note,
        "python_313_scientific_blocker": False,
        "n_heads": 7,
        "heads": catalog["heads"],
        "model_artifact_hashes": catalog["artifact_hashes"],
        "heads_catalog_sha256": sha256_file(OUT / "heads.json"),
        "confirmation_sha256_file_integrity_only": CONFIRMATION_SHA,
        "confirmation_status": CONFIRMATION_STATUS,
        "confirmation_accessed": False,
        "confirmation_encoded": False,
        "confirmation_scored": False,
        "no_qwen_confirmation_embeddings_exist": True,
        "oof_not_recomputed": True,
        "c_not_recomputed": True,
        "thresholds_not_recomputed": True,
        "ready_status_not_recomputed": True,
        "ready_for_confirmation_status_unchanged": "READY_FOR_CONFIRMATION",
        "development_fit_status_unchanged": "READY_FOR_CONFIRMATION",
        "training_pool": "all_eligible_v3_english_root_development_families",
        "n_development_families": 66,
    }
    write_json(HERE / "freeze_manifest.final_candidate.json", seal)
    write_json(OUT / "freeze_manifest.final_candidate.json", seal)
    print(
        json.dumps(
            {
                "final_candidate_status": "FROZEN_FOR_CONFIRMATION",
                "selected_C": FROZEN_C,
                "thresholds": FROZEN_THRESHOLDS,
                "python_version": versions["python"],
                "sklearn_version": versions["sklearn"],
                "numpy_version": versions["numpy"],
                "python_313_scientific_blocker": False,
                "confirmation_status": CONFIRMATION_STATUS,
                "confirmation_accessed": False,
                "seal_sha256": sha256_file(HERE / "freeze_manifest.final_candidate.json"),
                "model_artifact_hashes": catalog["artifact_hashes"],
                "support": {
                    act: {
                        "POS": catalog["heads"][act]["train_positive"],
                        "NEG": catalog["heads"][act]["train_negative"],
                        "AMB": catalog["heads"][act]["train_ambiguous_excluded"],
                    }
                    for act in ACTS
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
