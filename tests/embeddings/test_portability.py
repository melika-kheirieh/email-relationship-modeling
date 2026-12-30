"""Guards for embedding Docker/portability polish. No model download."""

from __future__ import annotations

from tests.helpers import ROOT
from tests.helpers.embeddings.semantic_decision import DOCS, SD02


import ast
from pathlib import Path

DOCKERFILE = ROOT / "docker" / "Dockerfile.embedding"
REQS = ROOT / "docker" / "requirements.embedding.txt"
VERIFY = ROOT / "docker" / "verify_cpu_torch.py"
SMOKE = ROOT / "tools" / "embedding_portability_smoke.py"
PORTABILITY = DOCS / "PORTABILITY.md"
MODELS = SD02 / "models.json"
PRODUCTION_REQS = ROOT / "requirements.txt"
PRODUCTION_DOCKERFILE = ROOT / "Dockerfile"
SUBMISSION_SRC = ROOT / "submission" / "src"


def test_portability_files_exist_and_production_stays_isolated():
    assert DOCKERFILE.is_file()
    assert REQS.is_file()
    assert VERIFY.is_file()
    assert SMOKE.is_file()
    assert PORTABILITY.is_file()
    assert PRODUCTION_DOCKERFILE.is_file()
    assert DOCKERFILE.read_text(encoding="utf-8") != PRODUCTION_DOCKERFILE.read_text(
        encoding="utf-8"
    )
    assert PRODUCTION_REQS.read_text(encoding="utf-8").strip() == "pytest==9.1.1"
    assert SUBMISSION_SRC.is_dir()


def test_dockerfile_is_cpu_only_python_311_and_omits_compilers():
    text = DOCKERFILE.read_text(encoding="utf-8")
    code_lines = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "python:3.11.15-slim-bookworm" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "torch==2.13.0" in text
    assert "libgomp1" in text
    assert "gcc" not in code_lines
    assert "g++" not in code_lines
    assert "nvidia" not in code_lines.lower()
    assert "CUDA" not in code_lines
    assert "docs/embeddings/PORTABILITY.md" in text
    assert "Model weights are not baked into this image" in text
    assert "HF_HOME=/models/huggingface" in text


def test_docker_requirements_omit_torch_and_match_experiment_pins():
    pins = [
        line.strip()
        for line in REQS.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert all(not line.startswith("torch") for line in pins)
    text = "\n".join(pins)
    assert "scikit-learn==1.6.1" in text
    assert "transformers==5.16.1" in text
    assert "numpy==2.4.6" in text
    assert "huggingface-hub==1.29.0" in text
    assert "tokenizers==0.23.1" in text


def test_smoke_uses_neutral_toy_text_and_frozen_revisions():
    source = SMOKE.read_text(encoding="utf-8")
    models = MODELS.read_text(encoding="utf-8")
    assert 'TOY_TEXT = "Portable embedding runtime smoke test."' in source
    assert "614241f622f53c4eeff9890bdc4f31cfecc418b3" in models
    assert "d128750597153bb5987e10b1c3493a34e5a4502a" in models
    assert "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3" in models
    assert "trust_remote_code=False" in source
    assert "final_diagnostic" in source
    assert "model_screen" in source
    assert "confirmation.jsonl" in source
    assert "lockbox" in source


def test_smoke_does_not_import_production_or_torch_at_module_level():
    tree = ast.parse(SMOKE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
            assert "torch" not in names
            assert "transformers" not in names
            assert "submission" not in names
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            assert root not in {"torch", "transformers", "submission"}


def test_portability_doc_covers_verified_cache_contract():
    text = PORTABILITY.read_text(encoding="utf-8")
    assert "HF_HOME=/models/huggingface" in text
    assert "HF_HUB_OFFLINE=1" in text
    assert "TRANSFORMERS_OFFLINE=1" in text
    assert "--network none" in text
    assert "email-embedding-eval" in text
    assert "Portable embedding runtime smoke test." in text
    assert "blobs/" in text
    assert "snapshots/" in text
    assert "EXPECTED / structurally supported" in text
    assert "bit-for-bit" in text or "bit-identical" in text
    assert "are **not** baked" in text or "not baked" in text.lower()
    assert ".hf-cache-docker-smoke" in text
    assert "614241f622f53c4eeff9890bdc4f31cfecc418b3" in text
    assert "d128750597153bb5987e10b1c3493a34e5a4502a" in text
    assert "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3" in text
    assert "first screen" in text
    assert "confirmation" in text


def test_verify_cpu_torch_rejects_cuda_and_nvidia_packages():
    source = VERIFY.read_text(encoding="utf-8")
    assert "torch.cuda.is_available()" in source
    assert "nvidia-" in source
    assert "2.13.0" in source
