"""What every step entry point returns, and the runner they share.

An entry point (preparation.search.search, classification.classify, ...) runs an
injected implementation over its inputs one by one, inside llm.run_context(run_id),
validates each output, and returns a StepResult:

    outputs   the outputs that passed validation
    failures  one per input whose implementation raised, whose output failed validation,
              or that the step could not take (stage "input"); a failure never stops the batch
    leads     SearchLeads the implementation returned with valid outputs (WithLeads)

Callers that want fail-fast call result.raise_for_failures(). Execution is sequential;
concurrency may be added later as an optional, non-breaking argument.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, JsonValue

from litkit import llm
from litkit.schemas import Provenance, SearchLead

T = TypeVar("T")
I = TypeVar("I")  # input item


class Failure(BaseModel):
    item_id: str  # the input it concerns: paper_id, document_id, mention_id, ...
    stage: Literal["input", "implementation", "validation"]
    error_type: str  # exception class name
    message: str
    output: JsonValue = None  # the rejected output, serialized to JSON-safe data


class StepFailed(RuntimeError):
    def __init__(self, result: StepResult):
        first = result.failures[0]
        super().__init__(
            f"{result.step} ({result.run_id}): {len(result.failures)} failure(s); first: "
            f"{first.item_id} [{first.stage}] {first.error_type}: {first.message}"
        )
        self.result = result


class StepResult(BaseModel, Generic[T]):
    step: str  # "search", "retrieve", "parse", "classify", "extract", "extract_assertions", "normalize"
    run_id: str
    outputs: list[T] = []
    failures: list[Failure] = []
    leads: list[SearchLead] = []

    def raise_for_failures(self) -> None:
        if self.failures:
            raise StepFailed(self)


@dataclass
class WithLeads(Generic[T]):
    """What an implementation returns when it also found search leads; an implementation
    without leads returns its output directly."""

    output: T
    leads: list[SearchLead] = field(default_factory=list)


def json_safe(obj: Any) -> JsonValue:
    """obj as JSON-compatible data; never raises (falls back to type name and repr)."""
    try:
        if isinstance(obj, BaseModel):
            data = obj.model_dump(mode="json")
        elif isinstance(obj, list | tuple):
            data = [json_safe(x) for x in obj]
        else:
            data = obj
        json.dumps(data)
        return data
    except Exception:  # noqa: BLE001 -- recording a failure must not fail
        return {"unserializable": type(obj).__name__, "repr": repr(obj)[:2000]}


def _provenances(output: Any) -> Iterable[Provenance]:
    prov = getattr(output, "provenance", None)
    if isinstance(prov, Provenance):
        yield prov
    for part in getattr(output, "components", None) or []:
        yield from _provenances(part)


def check_run_id(output: Any, run_id: str) -> None:
    """Every output (and every component of it) must say it was made in this run."""
    for p in _provenances(output):
        if p.run_id != run_id:
            raise ValueError(f"provenance.run_id {p.run_id!r} is not the step's run_id {run_id!r}")


def run_step(
    step: str,
    run_id: str,
    items: Iterable[I],
    *,
    key: Callable[[I], str],
    call: Callable[[I], Any],
    expect: type,
    validate: Callable[[I, Any], None],
    many: bool = False,
) -> StepResult:
    """Call `call(item)` for each item; `many`: the call returns a list of outputs. Each
    output must be an `expect`, pass check_run_id and `validate(item, output)`; its
    leads must carry the run_id too. Outputs that fail go to failures, serialized."""
    result: StepResult = StepResult(step=step, run_id=run_id)
    with llm.run_context(run_id):
        for item in items:
            item_id = key(item)
            try:
                returned = call(item)
            except Exception as e:  # noqa: BLE001 -- one item must not stop the batch
                result.failures.append(Failure(item_id=item_id, stage="implementation",
                                               error_type=type(e).__name__, message=str(e)[:2000]))
                continue
            leads: list[SearchLead] = []
            if isinstance(returned, WithLeads):
                returned, leads = returned.output, list(returned.leads)
            outputs = returned if many else [returned]
            try:
                if many and not isinstance(outputs, list):
                    raise TypeError(f"expected a list of {expect.__name__}, got {type(outputs).__name__}")
                for lead in leads:
                    if not isinstance(lead, SearchLead):
                        raise TypeError(f"expected SearchLead, got {type(lead).__name__}")
                    check_run_id(lead, run_id)
            except Exception as e:  # noqa: BLE001
                result.failures.append(Failure(item_id=item_id, stage="validation", error_type=type(e).__name__,
                                               message=str(e)[:2000], output=json_safe(returned)))
                continue
            valid = []
            for out in outputs:
                try:
                    if not isinstance(out, expect):
                        raise TypeError(f"expected {expect.__name__}, got {type(out).__name__}")
                    check_run_id(out, run_id)
                    validate(item, out)
                    valid.append(out)
                except Exception as e:  # noqa: BLE001
                    result.failures.append(Failure(item_id=item_id, stage="validation", error_type=type(e).__name__,
                                                   message=str(e)[:2000], output=json_safe(out)))
            result.outputs.extend(valid)
            if valid:
                result.leads.extend(leads)
    return result
