"""LLM access. Owner: core.

Module implementations depend only on the small `LLMClient` protocol at the end of this
file, passed in when they are constructed:

    response = client.complete(LLMRequest(operation, messages, output=MySchema))
    response.output        # parsed MySchema
    response.provenance(producer=..., run_id=...)

A pipeline passes its own client (Claude Agent, Codex, a cached or budgeted client, ...)
by writing a small adapter; `OpenRouterClient` is the default adapter, built on the
OpenRouter functions below (models by registry name, litkit/config/registry.yaml).

- Keys come from the environment or the nearest .env at or above the working directory
  (OPENROUTER_API_KEY).
- Models and providers come from the packaged config; a pipeline adds or replaces entries
  with its own YAML files named by LITKIT_REGISTRY / LITKIT_PROVIDERS.
- Transient errors (429, 5xx, non-JSON bodies, timeouts, connection errors) are retried with backoff;
  other HTTP errors and truncated responses (finish_reason == "length") raise LLMError.
- Every request sent to the provider, successful or not, is appended to the call log
  (LITKIT_LLM_LOG, default runs/llm_calls.jsonl under the working directory) with the run id
  (see run_context), model, tokens, cost and latency; prompts are not logged.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Generic, Literal, Protocol, TypeVar

import httpx
import yaml
from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, ValidationError

from litkit.schemas import Provenance

CONFIG_DIR = Path(__file__).resolve().parent / "config"  # packaged with litkit

T = TypeVar("T", bound=BaseModel)


class ModelSpec(BaseModel):
    name: str
    provider: str
    model_id: str
    temperature: float | None = 0.0
    max_tokens: int = 8192
    cost_per_1k_input_usd: float | None = None
    cost_per_1k_output_usd: float | None = None
    structured_output: Literal["json_schema", "json_object", "prompt_only"] = "json_schema"
    supports_temperature: bool = True
    extra_body: dict[str, Any] = {}


def _load_config(file: str, key: str, env: str) -> dict[str, Any]:
    """Packaged entries, then the entries of the file named by `env` (if set) added on
    top: a pipeline can add its own models or providers (e.g. an institutional gateway)
    without editing the package. An entry with the same name replaces the packaged one."""
    entries = dict(yaml.safe_load((CONFIG_DIR / file).read_text())[key])
    if override := os.environ.get(env):
        entries.update(yaml.safe_load(Path(override).read_text()).get(key) or {})
    return entries


@lru_cache(maxsize=1)
def load_models() -> dict[str, ModelSpec]:
    data = _load_config("registry.yaml", "models", "LITKIT_REGISTRY")
    return {name: ModelSpec(name=name, **entry) for name, entry in data.items()}


@lru_cache(maxsize=1)
def load_providers() -> dict[str, dict[str, Any]]:
    return _load_config("providers.yaml", "providers", "LITKIT_PROVIDERS")


def get_model(name: str) -> ModelSpec:
    models = load_models()
    if name not in models:
        raise KeyError(f"Unknown model {name!r}; add it to litkit/config/registry.yaml")
    return models[name]


class LLMError(RuntimeError):
    def __init__(self, error_type: str, message: str):
        super().__init__(f"{error_type}: {message}")
        self.error_type = error_type


class Completion(BaseModel):
    text: str
    model: str  # registry name
    model_id: str  # provider model id
    request_params: dict[str, Any]  # what was actually sent, minus messages
    finish_reason: str | None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    cost_source: Literal["reported", "estimated"] | None = None
    latency_s: float
    attempts: int
    response_id: str | None = None

    def provenance(
        self,
        producer: str,
        run_id: str,
        prompt_version: str | None = None,
        input_hash: str | None = None,
        code_revision: str | None = None,
    ) -> Provenance:
        """Provenance for a record produced from this completion."""
        return Provenance(
            producer=producer,
            model=self.model_id,
            model_params=self.request_params,
            prompt_version=prompt_version,
            code_revision=code_revision,
            input_hash=input_hash,
            run_id=run_id,
        )


_CLIENTS: dict[str, httpx.Client] = {}
_LOG_LOCK = threading.Lock()
_RUN_ID: ContextVar[str | None] = ContextVar("litkit_run_id", default=None)


@contextmanager
def run_context(run_id: str) -> Iterator[None]:
    """Tag every call made inside the block with run_id in the call log, so a run's cost
    can be totalled (run_cost). Context variables are not inherited by thread-pool
    workers: enter the block inside each worker, or submit with contextvars.copy_context().run.
    """
    token = _RUN_ID.set(run_id)
    try:
        yield
    finally:
        _RUN_ID.reset(token)


def current_run_id() -> str | None:
    """The run id set by the enclosing run_context, e.g. for a module's Provenance."""
    return _RUN_ID.get()


def _client(provider: str) -> httpx.Client:
    if provider not in _CLIENTS:
        load_dotenv(find_dotenv(usecwd=True))
        cfg = load_providers()[provider]
        key = os.environ.get(cfg["api_key_env"])
        if not key:
            raise LLMError("missing_key", f"set {cfg['api_key_env']} in the environment or in .env")
        _CLIENTS[provider] = httpx.Client(
            base_url=cfg["base_url"], headers={"Authorization": f"Bearer {key}"}
        )
    return _CLIENTS[provider]


def _log_path() -> Path:
    return Path(os.environ.get("LITKIT_LLM_LOG", "runs/llm_calls.jsonl"))


def _log(entry: dict[str, Any]) -> None:
    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK, path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def run_cost(run_id: str) -> float:
    """Total cost in USD of the logged calls of one run (calls without a cost count as 0)."""
    path = _log_path()
    if not path.exists():
        return 0.0
    with path.open() as f:
        entries = [json.loads(line) for line in f if line.strip()]
    return sum(e.get("cost_usd") or 0.0 for e in entries if e.get("run_id") == run_id)


def _estimate_cost(spec: ModelSpec, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    if spec.cost_per_1k_input_usd is None or prompt_tokens is None:
        return None
    cost = prompt_tokens / 1000 * spec.cost_per_1k_input_usd
    if completion_tokens is not None and spec.cost_per_1k_output_usd is not None:
        cost += completion_tokens / 1000 * spec.cost_per_1k_output_usd
    return cost


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


def complete(
    model: str,
    messages: list[dict],
    response_format: dict[str, Any] | None = None,
    max_retries: int = 3,
    timeout: float = 300,
) -> Completion:
    """Send one chat completion request and return the model's text with usage and cost."""
    spec = get_model(model)
    provider = load_providers()[spec.provider]
    params: dict[str, Any] = {"model": spec.model_id, "max_tokens": spec.max_tokens}
    if spec.supports_temperature and spec.temperature is not None:
        params["temperature"] = spec.temperature
    if response_format:
        params["response_format"] = response_format
    extra_body = {**provider.get("extra_body", {}), **spec.extra_body}
    request_params = {
        **{k: v for k, v in params.items() if k != "response_format"},
        "response_format_type": response_format["type"] if response_format else None,
        **extra_body,
    }
    log = {"run_id": _RUN_ID.get(), "model": model, "model_id": spec.model_id}

    client = _client(spec.provider)
    delay, attempt, start = 2.0, 0, time.monotonic()
    while True:
        attempt += 1
        error: LLMError | None = None
        try:
            r = client.post(
                "/chat/completions",
                json={**params, **extra_body, "messages": messages},
                timeout=timeout,
            )
            try:
                body = r.json() if r.content else {}
            except ValueError:  # e.g. an HTML error page from a gateway
                body = None
            if not isinstance(body, dict):
                body = {}
                if r.status_code == 200:
                    error, retry = LLMError("bad_json", r.text[:500]), True
            if error is None and (r.status_code != 200 or "error" in body):
                err = body.get("error")
                status = err.get("code", r.status_code) if isinstance(err, dict) else r.status_code
                status = status if isinstance(status, int) else r.status_code
                error = LLMError(f"HTTP{status}", str(body.get("error", r.text))[:500])
                retry = _retryable(status)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            error, retry = LLMError(type(e).__name__, str(e)), True

        if error is not None:
            if retry and attempt <= max_retries:
                time.sleep(delay)
                delay *= 2
                continue
            _log({**log, "time": datetime.now(UTC).isoformat(), "ok": False,
                  "error_type": error.error_type, "attempts": attempt,
                  "latency_s": time.monotonic() - start})
            raise error
        break

    choice = (body.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    usage = body.get("usage") or {}
    reported = usage.get("cost")
    completion = Completion(
        text=text,
        model=model,
        model_id=spec.model_id,
        request_params=request_params,
        finish_reason=choice.get("finish_reason"),
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost_usd=reported if reported is not None
        else _estimate_cost(spec, usage.get("prompt_tokens"), usage.get("completion_tokens")),
        cost_source="reported" if reported is not None else ("estimated" if usage else None),
        latency_s=time.monotonic() - start,
        attempts=attempt,
        response_id=body.get("id"),
    )
    problem = (
        LLMError("truncated", f"finish_reason=length at max_tokens={spec.max_tokens}")
        if completion.finish_reason == "length"
        else LLMError("empty", "no content in response") if not text else None
    )
    _log({**log, "time": datetime.now(UTC).isoformat(), "ok": problem is None,
          "error_type": problem.error_type if problem else None,
          **completion.model_dump(include={"prompt_tokens", "completion_tokens", "cost_usd",
                                           "cost_source", "latency_s", "attempts", "response_id",
                                           "finish_reason"})})
    if problem:
        raise problem
    return completion


def _structured_request(
    spec: ModelSpec, messages: list[dict], schema: type[BaseModel]
) -> tuple[list[dict], dict[str, Any] | None]:
    """Messages and response_format for the model's structured-output capability."""
    json_schema = schema.model_json_schema()
    if spec.structured_output == "json_schema":
        return messages, {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": json_schema},
        }
    instruction = {
        "role": "system",
        "content": "Return only a JSON object matching this JSON schema:\n" + json.dumps(json_schema),
    }
    response_format = {"type": "json_object"} if spec.structured_output == "json_object" else None
    return [instruction, *messages], response_format


def complete_structured(
    model: str, messages: list[dict], schema: type[T], max_retries: int = 2, **kwargs
) -> tuple[T, Completion]:
    """Return the model's response parsed into `schema`, and the completion it came from.

    The schema is sent the way the model supports (JSON-schema response format, JSON
    mode + schema in the prompt, or prompt only). Output that fails validation is sent
    back to the model with the error, up to `max_retries` times. Pass the shape the model
    should produce (e.g. decision + rationale), not a full record: the calling module adds
    ids and provenance (see Completion.provenance).
    """
    messages, response_format = _structured_request(get_model(model), messages, schema)
    for attempt in range(max_retries + 1):
        completion = complete(model, messages, response_format=response_format, **kwargs)
        try:
            return schema.model_validate_json(completion.text), completion
        except ValidationError as e:
            if attempt == max_retries:
                raise
            messages = [
                *messages,
                {"role": "assistant", "content": completion.text},
                {"role": "user", "content": f"Invalid output:\n{e}\nReturn JSON matching the schema."},
            ]
    raise AssertionError("unreachable")


# --- Injectable client ----------------------------------------------------------


@dataclass(frozen=True)
class LLMRequest(Generic[T]):
    """One structured call. operation names the call (e.g. "screening.reviewer_a") so an
    adapter can route it (model per operation) and log it; metadata is passed through to
    the adapter untouched (e.g. {"paper_id": ...} for cost attribution)."""

    operation: str
    messages: list[dict[str, str]]  # chat messages: [{"role": "system" | "user", "content": ...}, ...]
    output: type[T]  # pydantic model the response is parsed into
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMResponse(Generic[T]):
    output: T  # parsed and validated
    model: str | None = None  # provider model id
    model_params: dict[str, Any] = field(default_factory=dict)  # what was sent (temperature, ...)
    usage: dict[str, Any] = field(default_factory=dict)  # e.g. prompt_tokens, completion_tokens
    cost_usd: float | None = None
    cached: bool = False  # served from a cache, no new model call

    def provenance(
        self,
        producer: str,
        run_id: str,
        prompt_version: str | None = None,
        input_hash: str | None = None,
        code_revision: str | None = None,
    ) -> Provenance:
        """Provenance for a record produced from this response."""
        return Provenance(
            producer=producer,
            model=self.model,
            model_params=self.model_params,
            prompt_version=prompt_version,
            code_revision=code_revision,
            input_hash=input_hash,
            run_id=run_id,
        )


class LLMClient(Protocol):
    def complete(self, request: LLMRequest[T]) -> LLMResponse[T]:
        """Return the parsed output or raise; retries, caching and budgets are the client's business."""
        ...


class OpenRouterClient:
    """Default LLMClient: OpenRouter through complete_structured.
    models: one registry name for every operation, or {operation: registry name} with an
    optional "default" entry."""

    def __init__(self, models: str | dict[str, str]):
        self.models = {"default": models} if isinstance(models, str) else dict(models)

    def complete(self, request: LLMRequest[T]) -> LLMResponse[T]:
        name = self.models.get(request.operation) or self.models.get("default")
        if name is None:
            raise KeyError(f"no model for operation {request.operation!r} and no default")
        parsed, c = complete_structured(name, request.messages, request.output)
        return LLMResponse(
            output=parsed,
            model=c.model_id,
            model_params=c.request_params,
            usage={"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens},
            cost_usd=c.cost_usd,
        )


# --- Cost accounting, independent of the client ------------------------------------


class RunCost(BaseModel):
    """What the LLM calls of one run cost, as reported by the client's responses."""

    calls: int = 0
    cached_calls: int = 0  # served from a cache (no new model call)
    unpriced_calls: int = 0  # new calls whose client reported no cost
    cost_usd: float = 0.0  # sum of the reported costs

    @property
    def complete(self) -> bool:
        """True when every new call reported its cost, so cost_usd is the full cost."""
        return self.unpriced_calls == 0


class CostLedger:
    """Totals LLMResponses per run id (the run_context active when the call was made),
    whichever client produced them: OpenRouter, a Claude / Codex adapter, a cache.

        ledger = CostLedger()
        classifier = MyClassifier(ledger.wrap(client))
        with run_context("run-1"):
            ...
        ledger.run("run-1")  # RunCost

    Calls made outside any run_context are recorded under run id None. run_context does
    not reach thread-pool workers by itself (see run_context)."""

    def __init__(self) -> None:
        self._runs: dict[str | None, RunCost] = {}
        self._lock = threading.Lock()

    def record(self, run_id: str | None, response: LLMResponse) -> None:
        with self._lock:
            r = self._runs.setdefault(run_id, RunCost())
            r.calls += 1
            if response.cached:
                r.cached_calls += 1
            elif response.cost_usd is None:
                r.unpriced_calls += 1
            else:
                r.cost_usd += response.cost_usd

    def run(self, run_id: str | None) -> RunCost:
        with self._lock:
            return self._runs.get(run_id, RunCost()).model_copy()

    def wrap(self, client: LLMClient) -> LLMClient:
        """A client that records every response of `client` in this ledger."""
        return _LedgerClient(client, self)


class _LedgerClient:
    def __init__(self, inner: LLMClient, ledger: CostLedger):
        self.inner, self.ledger = inner, ledger

    def complete(self, request: LLMRequest[T]) -> LLMResponse[T]:
        response = self.inner.complete(request)
        self.ledger.record(current_run_id(), response)
        return response
