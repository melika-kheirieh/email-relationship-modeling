#!/usr/bin/env python3
"""Development-only runner for the LLM tone shadow experiment."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

AXES = ("formality", "warmth", "directness", "urgency", "deference")
ACTS = {"REQUEST", "ESCALATION", "APOLOGY", "APPROVAL", "COMPLAINT", "FYI", "SOCIAL"}
VERDICTS = {"SCORED", "INSUFFICIENT_EVIDENCE"}
CONFIDENCE_RANKS = {"LOW", "MEDIUM", "HIGH"}
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AVALAI_BASE_URL_ID = "https://api.avalai.ir/v1"
OPENAI_BASE_URL_ID = "https://api.openai.com/v1"
SUPPORTED_PROVIDERS = {"openai", "avalai"}
CAPABILITY_CASE_ID = "en_polite_request"
SECURITY_SMOKE_CASE_IDS = (
    "en_polite_request",
    "fr_tomorrow",
    "en_prompt_injection_request",
)


@dataclass(frozen=True)
class ProviderResult:
    text: str
    model: str | None = None
    request_id: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class ShadowProvider(Protocol):
    provider_id: str
    api_family: str
    request_mechanism: str
    structured_output: str
    base_url_id: str

    def transport_schema(
        self, canonical_schema: dict[str, Any]
    ) -> dict[str, Any]: ...

    def complete(
        self, *, prompt: str, schema: dict[str, Any], model: str, timeout: float
    ) -> ProviderResult: ...


def normalize_base_url(base_url: str) -> str:
    """Normalize a non-secret HTTPS endpoint and reject credential-bearing URLs."""
    parsed = urlsplit(base_url.strip())
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("EMAIL_PIPELINE_LLM_BASE_URL must be an absolute HTTPS URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "EMAIL_PIPELINE_LLM_BASE_URL must not contain credentials, query, or fragment"
        )
    try:
        parsed_port = parsed.port
    except ValueError:
        raise ValueError("EMAIL_PIPELINE_LLM_BASE_URL contains an invalid port") from None
    port = f":{parsed_port}" if parsed_port else ""
    netloc = f"{parsed.hostname.lower()}{port}"
    path = parsed.path.rstrip("/")
    normalized = urlunsplit(("https", netloc, path, "", ""))
    if normalized != AVALAI_BASE_URL_ID:
        raise ValueError("EMAIL_PIPELINE_LLM_BASE_URL must target the documented AvalAI endpoint")
    return normalized


def build_avalai_transport_schema(
    canonical_schema: dict[str, Any],
) -> dict[str, Any]:
    """Build AvalAI's narrow nullable-tone wire encoding, or fail closed."""
    try:
        tone = canonical_schema["properties"]["tone"]
    except (KeyError, TypeError):
        raise ValueError("canonical tone schema does not match the AvalAI rewrite") from None

    if not isinstance(tone, dict) or set(tone) != {"anyOf"}:
        raise ValueError("canonical tone schema does not match the AvalAI rewrite")
    branches = tone["anyOf"]
    if not isinstance(branches, list) or len(branches) != 2:
        raise ValueError("canonical tone schema does not match the AvalAI rewrite")
    tone_object, null_branch = branches
    expected_properties = {
        axis: {"type": "integer", "minimum": 1, "maximum": 5}
        for axis in AXES
    }
    expected_tone_object = {
        "type": "object",
        "additionalProperties": False,
        "required": list(AXES),
        "properties": expected_properties,
    }
    if tone_object != expected_tone_object or null_branch != {"type": "null"}:
        raise ValueError("canonical tone schema does not match the AvalAI rewrite")

    transport_schema = copy.deepcopy(canonical_schema)
    transport_tone = copy.deepcopy(tone_object)
    transport_tone["type"] = ["object", "null"]
    transport_schema["properties"]["tone"] = transport_tone
    return transport_schema


class _ResponsesProviderBase:
    api_family = "responses"
    request_mechanism = "responses_json_schema"
    structured_output = "json_schema_strict"

    def complete(
        self, *, prompt: str, schema: dict[str, Any], model: str, timeout: float
    ) -> ProviderResult:
        response = self._client.with_options(timeout=timeout).responses.create(
            model=model,
            input=[{"role": "user", "content": prompt}],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "email_pipeline_tone_shadow",
                    "strict": True,
                    "schema": schema,
                }
            },
            store=False,
        )
        usage = getattr(response, "usage", None)
        return ProviderResult(
            text=response.output_text,
            model=getattr(response, "model", model),
            request_id=_safe_request_id(
                getattr(response, "_request_id", None)
                or getattr(response, "request_id", None)
            ),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
        )


class OpenAIResponsesProvider(_ResponsesProviderBase):
    """Experiment-only direct OpenAI transport using the official SDK."""

    provider_id = "openai"
    base_url_id = OPENAI_BASE_URL_ID

    def __init__(
        self,
        *,
        api_key: str,
        timeout: float,
        client_factory: Any | None = None,
    ) -> None:
        if client_factory is None:
            from openai import OpenAI  # Optional dependency stays out of production.

            client_factory = OpenAI
        self._client = client_factory(
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def transport_schema(
        self, canonical_schema: dict[str, Any]
    ) -> dict[str, Any]:
        return canonical_schema


class AvalAIResponsesProvider(_ResponsesProviderBase):
    """Experiment-only AvalAI transport using the official OpenAI SDK."""

    provider_id = "avalai"

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        timeout: float,
        client_factory: Any | None = None,
    ) -> None:
        if client_factory is None:
            from openai import OpenAI  # Optional dependency stays out of production.

            client_factory = OpenAI

        self.base_url_id = normalize_base_url(base_url)
        # The credential is handed directly to SDK construction and is not retained
        # by this provider or included in any experiment metadata/fingerprint.
        self._client = client_factory(
            api_key=api_key,
            base_url=self.base_url_id,
            timeout=timeout,
            max_retries=0,  # Retries are bounded and recorded by this runner.
        )

    def transport_schema(
        self, canonical_schema: dict[str, Any]
    ) -> dict[str, Any]:
        return build_avalai_transport_schema(canonical_schema)


def provider_from_environment(
    *,
    provider_id: str,
    timeout: float,
    environ: Any = os.environ,
    client_factory: Any | None = None,
) -> ShadowProvider:
    """Construct exactly the explicitly selected provider and credential path."""
    if provider_id not in SUPPORTED_PROVIDERS:
        raise ValueError("EMAIL_PIPELINE_LLM_PROVIDER must be 'openai' or 'avalai'")
    if provider_id == "openai":
        api_key = environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY must be set for provider=openai")
        return OpenAIResponsesProvider(
            api_key=api_key,
            timeout=timeout,
            client_factory=client_factory,
        )

    api_key = environ.get("AVALAI_API_KEY")
    if not api_key:
        raise ValueError("AVALAI_API_KEY must be set for provider=avalai")
    base_url = environ.get("EMAIL_PIPELINE_LLM_BASE_URL")
    if not base_url:
        raise ValueError("EMAIL_PIPELINE_LLM_BASE_URL must be set for provider=avalai")
    return AvalAIResponsesProvider(
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        client_factory=client_factory,
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def render_prompt(template: str, *, language: str, authored_text: str) -> str:
    replacements = {
        "{{LANGUAGE_JSON}}": json.dumps(language, ensure_ascii=False),
        "{{AUTHORED_TEXT_JSON}}": json.dumps(authored_text, ensure_ascii=False),
    }
    rendered = template
    for marker, replacement in replacements.items():
        if rendered.count(marker) != 1:
            raise ValueError(f"prompt template must contain exactly one {marker}")
        rendered = rendered.replace(marker, replacement)
    return rendered


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def schema_hash(schema: dict[str, Any]) -> str:
    canonical = json.dumps(
        schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def request_fingerprint(
    *,
    prompt_digest: str,
    canonical_schema_digest: str,
    transport_schema_digest: str,
    model: str,
    provider_id: str,
    api_family: str,
    request_mechanism: str,
    base_url_id: str,
) -> str:
    contract = json.dumps(
        {
            "api_family": api_family,
            "base_url_id": base_url_id,
            "model": model,
            "prompt_hash": prompt_digest,
            "provider": provider_id,
            "request_mechanism": request_mechanism,
            "canonical_schema_hash": canonical_schema_digest,
            "transport_schema_hash": transport_schema_digest,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(contract.encode("utf-8")).hexdigest()


_RATE_HEADER_FIELDS = {
    "retry_after": "retry-after",
    "limit_requests": "x-ratelimit-limit-requests",
    "remaining_requests": "x-ratelimit-remaining-requests",
    "reset_requests": "x-ratelimit-reset-requests",
    "limit_tokens": "x-ratelimit-limit-tokens",
    "remaining_tokens": "x-ratelimit-remaining-tokens",
    "reset_tokens": "x-ratelimit-reset-tokens",
    "limit_project_tokens": "x-ratelimit-limit-project-tokens",
    "remaining_project_tokens": "x-ratelimit-remaining-project-tokens",
    "reset_project_tokens": "x-ratelimit-reset-project-tokens",
}
_SAFE_PROVIDER_CODES = {
    "authentication_error",
    "insufficient_quota",
    "invalid_api_key",
    "invalid_model",
    "invalid_request",
    "model_not_found",
    "permission_denied",
    "rate_limit_exceeded",
    "unsupported_endpoint",
    "unsupported_feature",
}
_SAFE_PROVIDER_TYPES = {
    "authentication_error",
    "invalid_request_error",
    "not_found_error",
    "permission_error",
    "rate_limit_error",
}


def _safe_request_id(value: Any) -> str | None:
    if not isinstance(value, str) or not 1 <= len(value) <= 200:
        return None
    return value if all(character.isalnum() or character in "._:-" for character in value) else None


def _safe_rate_value(value: Any) -> str | None:
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        return None
    allowed = set("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .,:+-")
    return value if all(character in allowed for character in value) else None


def _safe_provider_field(value: Any, allowed: set[str]) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in allowed else None


def _header_value(headers: Any, name: str) -> str | None:
    if headers is None or not hasattr(headers, "get"):
        return None
    return _safe_rate_value(headers.get(name))


def _is_exhausted(value: str | None) -> bool:
    if value is None:
        return False
    try:
        return float(value) <= 0
    except ValueError:
        return False


def _classify_transport_failure(diagnostics: dict[str, Any]) -> str:
    kind = str(diagnostics["exception_class"]).lower()
    status = diagnostics["http_status"]
    code = diagnostics["provider_error_code"]
    if "timeout" in kind:
        return "timeout"
    if status == 401 or "authentication" in kind or code in {
        "authentication_error",
        "invalid_api_key",
    }:
        return "authentication"
    if status == 403 or "permission" in kind or code == "permission_denied":
        return "permission"
    if code in {"model_not_found", "invalid_model"}:
        return "model_availability"
    if status == 429 or "ratelimit" in kind or code in {
        "rate_limit_exceeded",
        "insufficient_quota",
    }:
        if _is_exhausted(diagnostics["remaining_project_tokens"]):
            return "project_token_rate_limit"
        if _is_exhausted(diagnostics["remaining_tokens"]):
            return "token_rate_limit"
        if _is_exhausted(diagnostics["remaining_requests"]):
            return "request_rate_limit"
        return "generic_rate_limit_or_quota"
    if status in {404, 405, 501} or code in {
        "unsupported_endpoint",
        "unsupported_feature",
    }:
        return "endpoint_or_capability"
    if status in {400, 422} or code == "invalid_request":
        return "invalid_request"
    return "other_transport"


def _safe_provider_error(exc: Exception) -> dict[str, Any]:
    """Capture only allowlisted structured transport fields, never raw text/body."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        response_status = getattr(response, "status_code", None)
        status = response_status if isinstance(response_status, int) else None
    request_id = _safe_request_id(
        getattr(exc, "request_id", None)
        or (headers.get("x-request-id") if headers is not None and hasattr(headers, "get") else None)
    )
    diagnostics: dict[str, Any] = {
        "exception_class": type(exc).__name__,
        "message": (
            "provider timeout"
            if "timeout" in type(exc).__name__.lower()
            else "provider call failed"
        ),
        "http_status": status,
        "x_request_id": request_id,
        "provider_error_code": _safe_provider_field(
            getattr(exc, "code", None), _SAFE_PROVIDER_CODES
        ),
        "provider_error_type": _safe_provider_field(
            getattr(exc, "type", None), _SAFE_PROVIDER_TYPES
        ),
    }
    for field, header in _RATE_HEADER_FIELDS.items():
        diagnostics[field] = _header_value(headers, header)
    diagnostics["classification"] = _classify_transport_failure(diagnostics)
    return diagnostics


def validate_prediction(value: Any, authored_text: str) -> tuple[bool, bool, list[str]]:
    """Return (schema_valid, semantic_valid, errors)."""
    errors: list[str] = []
    required = {"verdict", "tone", "acts", "confidence_rank", "evidence_quote"}
    if not isinstance(value, dict):
        return False, False, ["prediction must be an object"]
    if set(value) != required:
        errors.append("prediction keys do not exactly match schema")
    verdict = value.get("verdict")
    if verdict not in VERDICTS:
        errors.append("invalid verdict")
    confidence = value.get("confidence_rank")
    if confidence not in CONFIDENCE_RANKS:
        errors.append("invalid confidence_rank")
    acts = value.get("acts")
    if not isinstance(acts, list) or any(not isinstance(act, str) or act not in ACTS for act in acts):
        errors.append("invalid acts")
    elif len(acts) != len(set(acts)):
        errors.append("acts must be unique")
    quote = value.get("evidence_quote")
    if not isinstance(quote, str):
        errors.append("evidence_quote must be a string")
    tone = value.get("tone")
    if tone is not None:
        if not isinstance(tone, dict) or set(tone) != set(AXES):
            errors.append("tone must contain exactly five axes")
        elif any(
            isinstance(tone[axis], bool)
            or not isinstance(tone[axis], int)
            or not 1 <= tone[axis] <= 5
            for axis in AXES
        ):
            errors.append("tone axes must be integers from 1 to 5")
    schema_valid = not errors

    semantic_errors: list[str] = []
    if schema_valid and verdict == "SCORED":
        if tone is None:
            semantic_errors.append("SCORED requires tone")
        if not quote:
            semantic_errors.append("SCORED requires non-empty evidence_quote")
        elif quote not in authored_text:
            semantic_errors.append("evidence_quote is not an exact substring")
    elif schema_valid and verdict == "INSUFFICIENT_EVIDENCE":
        if tone is not None:
            semantic_errors.append("INSUFFICIENT_EVIDENCE requires null tone")
        if acts:
            semantic_errors.append("INSUFFICIENT_EVIDENCE requires no acts")
        if quote != "":
            semantic_errors.append("INSUFFICIENT_EVIDENCE requires empty evidence_quote")
    errors.extend(semantic_errors)
    return schema_valid, schema_valid and not semantic_errors, errors


def _cost(
    result: ProviderResult,
    input_price_per_million: float | None,
    output_price_per_million: float | None,
) -> float | None:
    if input_price_per_million is None or output_price_per_million is None:
        return None
    if result.input_tokens is None or result.output_tokens is None:
        return None
    return round(
        (result.input_tokens * input_price_per_million
         + result.output_tokens * output_price_per_million) / 1_000_000,
        10,
    )


def run_cases(
    *,
    cases: list[dict[str, Any]],
    prompt_template: str,
    schema: dict[str, Any],
    provider: ShadowProvider,
    model: str,
    timeout: float = 30.0,
    max_retries: int = 1,
    repeat_case_ids: set[str] | None = None,
    repeats: int = 1,
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
    run_purpose: str = "development_eval",
) -> list[dict[str, Any]]:
    if max_retries < 0 or repeats < 1:
        raise ValueError("max_retries must be >= 0 and repeats must be >= 1")
    repeat_case_ids = repeat_case_ids or set()
    known_ids = {case["id"] for case in cases}
    unknown = repeat_case_ids - known_ids
    if unknown:
        raise ValueError(f"unknown repeat case ids: {sorted(unknown)}")

    provider_id = getattr(provider, "provider_id", "test")
    api_family = getattr(provider, "api_family", "fake")
    request_mechanism = getattr(provider, "request_mechanism", "fake")
    structured_output = getattr(provider, "structured_output", "fake")
    base_url_id = getattr(provider, "base_url_id", "fake://local")

    rows: list[dict[str, Any]] = []
    canonical_schema_digest = schema_hash(schema)
    prepare_transport_schema = getattr(provider, "transport_schema", None)
    transport_schema = (
        prepare_transport_schema(schema)
        if callable(prepare_transport_schema)
        else schema
    )
    transport_schema_digest = schema_hash(transport_schema)
    for case in cases:
        repeat_total = repeats if case["id"] in repeat_case_ids else 1
        for repeat_index in range(repeat_total):
            prompt = render_prompt(
                prompt_template,
                language=case["language"],
                authored_text=case["authored_text"],
            )
            prompt_digest = prompt_hash(prompt)
            started = time.perf_counter()
            failures: list[dict[str, str]] = []
            result: ProviderResult | None = None
            for attempt in range(max_retries + 1):
                try:
                    result = provider.complete(
                        prompt=prompt,
                        schema=transport_schema,
                        model=model,
                        timeout=timeout,
                    )
                    break
                except Exception as exc:  # Provider boundary records failures uniformly.
                    failures.append(_safe_provider_error(exc))
                    if attempt == max_retries:
                        break
            latency_ms = round((time.perf_counter() - started) * 1000, 3)
            prediction = None
            schema_valid = False
            semantic_valid = False
            validation_errors: list[str] = []
            if result is not None:
                try:
                    prediction = json.loads(result.text)
                except (TypeError, json.JSONDecodeError) as exc:
                    validation_errors = [f"malformed JSON: {exc}"]
                else:
                    schema_valid, semantic_valid, validation_errors = validate_prediction(
                        prediction, case["authored_text"]
                    )
            error = None
            if failures or validation_errors:
                error = {
                    "provider_failures": failures,
                    "validation_errors": validation_errors,
                }
            final_failure = failures[-1] if failures else None
            request_id = _safe_request_id(
                result.request_id if result is not None else None
            ) or (final_failure["x_request_id"] if final_failure else None)
            if semantic_valid:
                failure_class = None
            elif result is None and final_failure:
                failure_class = final_failure["classification"]
            elif run_purpose == "capability_smoke":
                failure_class = "endpoint_or_capability"
            elif run_purpose == "security_schema_smoke":
                failure_class = "smoke_validation_failure"
            else:
                failure_class = "invalid_model_response"
            rows.append({
                "case_id": case["id"],
                "provider": provider_id,
                "gateway": provider_id,
                "model": model,
                "upstream_model": model,
                "response_model": result.model if result else None,
                "api_family": api_family,
                "request_mechanism": request_mechanism,
                "structured_output": structured_output,
                "base_url_id": base_url_id,
                "run_purpose": run_purpose,
                "request_id": request_id,
                "prompt_hash": prompt_digest,
                "schema_hash": canonical_schema_digest,
                "canonical_schema_hash": canonical_schema_digest,
                "transport_schema_hash": transport_schema_digest,
                "request_fingerprint": request_fingerprint(
                    prompt_digest=prompt_digest,
                    canonical_schema_digest=canonical_schema_digest,
                    transport_schema_digest=transport_schema_digest,
                    model=model,
                    provider_id=provider_id,
                    api_family=api_family,
                    request_mechanism=request_mechanism,
                    base_url_id=base_url_id,
                ),
                "repeat_index": repeat_index,
                "response_valid": semantic_valid,
                "schema_valid": schema_valid,
                "semantic_valid": semantic_valid,
                "prediction": prediction,
                "latency_ms": latency_ms,
                "usage": {
                    "input_tokens": result.input_tokens if result else None,
                    "output_tokens": result.output_tokens if result else None,
                    "total_tokens": result.total_tokens if result else None,
                },
                "cost_usd": _cost(
                    result, input_price_per_million, output_price_per_million
                ) if result else None,
                "retry_count": max(0, len(failures) - (1 if result is None else 0)),
                "attempt_count": len(failures) + (1 if result is not None else 0),
                "error": error,
                "failure_class": failure_class,
                "capability_passed": (
                    semantic_valid if run_purpose == "capability_smoke" else None
                ),
            })
    return rows


def select_cases(
    cases: list[dict[str, Any]], selected_ids: list[str]
) -> list[dict[str, Any]]:
    if not selected_ids:
        return cases
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("--case-id values must be unique")
    by_id = {case["id"]: case for case in cases}
    unknown = set(selected_ids) - set(by_id)
    if unknown:
        raise ValueError(f"unknown case ids: {sorted(unknown)}")
    return [by_id[case_id] for case_id in selected_ids]


def validate_smoke_configuration(
    *,
    run_purpose: str,
    selected_ids: list[str],
    repeat_case_ids: list[str],
    repeats: int,
    max_retries: int,
    output: Path,
) -> None:
    if run_purpose == "capability_smoke" and selected_ids != [CAPABILITY_CASE_ID]:
        raise ValueError(
            f"capability_smoke requires exactly --case-id {CAPABILITY_CASE_ID}"
        )
    if run_purpose == "security_schema_smoke" and tuple(selected_ids) != SECURITY_SMOKE_CASE_IDS:
        raise ValueError(
            "security_schema_smoke requires the documented three --case-id values"
        )
    if run_purpose != "development_eval" and (repeat_case_ids or repeats != 1):
        raise ValueError("smoke runs do not permit repeats")
    if run_purpose != "development_eval" and max_retries != 0:
        raise ValueError("smoke runs require --max-retries 0")
    submission_output = (ROOT / "submission" / "output").resolve()
    if run_purpose != "development_eval" and output.resolve().is_relative_to(
        submission_output
    ):
        raise ValueError("smoke output must be outside submission/output")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=HERE / "dev_cases.jsonl")
    parser.add_argument("--prompt", type=Path, default=HERE / "prompt.md")
    parser.add_argument("--schema", type=Path, default=HERE / "output_schema.json")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--repeat-case", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument(
        "--run-purpose",
        choices=("development_eval", "capability_smoke", "security_schema_smoke"),
        default="development_eval",
    )
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    args = parser.parse_args()

    provider_id = os.environ.get("EMAIL_PIPELINE_LLM_PROVIDER")
    model = os.environ.get("EMAIL_PIPELINE_LLM_MODEL")
    if not provider_id:
        parser.error("EMAIL_PIPELINE_LLM_PROVIDER must be set to 'openai' or 'avalai'")
    if not model:
        parser.error("EMAIL_PIPELINE_LLM_MODEL must be set; no model is assumed")
    try:
        validate_smoke_configuration(
            run_purpose=args.run_purpose,
            selected_ids=args.case_id,
            repeat_case_ids=args.repeat_case,
            repeats=args.repeats,
            max_retries=args.max_retries,
            output=args.output,
        )
        cases = select_cases(load_jsonl(args.cases), args.case_id)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        provider = provider_from_environment(
            provider_id=provider_id,
            timeout=args.timeout,
        )
    except (ValueError, ImportError) as exc:
        parser.error(str(exc))
    except Exception:
        parser.error("provider SDK client initialization failed")
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    prompt_template = args.prompt.read_text(encoding="utf-8")
    rows = run_cases(
        cases=cases,
        prompt_template=prompt_template,
        schema=schema,
        provider=provider,
        model=model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        repeat_case_ids=set(args.repeat_case),
        repeats=args.repeats,
        input_price_per_million=args.input_price_per_million,
        output_price_per_million=args.output_price_per_million,
        run_purpose=args.run_purpose,
    )
    write_jsonl(args.output, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
