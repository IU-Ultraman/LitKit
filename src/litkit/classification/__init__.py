"""Module 2, classification: screening, study type and other categorization tasks behind
one interface. The task (labels, criteria, instructions) changes; the interface does not.

Implementations take their LLM as an `litkit.llm.LLMClient` when constructed, so a
pipeline passes its own client (OpenRouter, Claude Agent, Codex, a cache, ...).
"""
from __future__ import annotations

from typing import Protocol

from litkit.results import Failure, StepResult, WithLeads, run_step
from litkit.schemas import Classification, ClassificationTask, Document, Paper


class Classifier(Protocol):
    strategy: str  # recorded as provenance.producer so strategies can be compared

    def classify(
        self, paper: Paper, document: Document | None, task: ClassificationTask
    ) -> Classification | WithLeads[Classification]:
        """document: of kind task.input, or None when only metadata is available. A
        classifier that decides from metadata alone returns document_id=None.
        Multi-model strategies (e.g. two reviewers and a judge) put the decisions they
        combined in `components`. Use llm.current_run_id() for Provenance.run_id.
        Return WithLeads(decision, leads) to hand back search leads found on the way."""
        ...


def check_labels(labels: list[str], task: ClassificationTask) -> None:
    """The one label-set rule, used for model decisions, human judgments, benchmark gold
    and final results: at least one label, all known, no duplicates, exactly one unless
    the task is multi_label, and the abstain label only on its own."""
    if not labels:
        raise ValueError("no label")
    if unknown := [x for x in labels if x not in task.labels]:
        raise ValueError(f"labels {unknown} are not among {task.labels}")
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate labels {labels}")
    if len(labels) > 1 and not task.multi_label:
        raise ValueError(f"task {task.task_id} takes one label, got {labels}")
    if task.abstain_label in labels and len(labels) > 1:
        raise ValueError(f"abstain label {task.abstain_label!r} cannot be combined with others")


def labels_of(value: object) -> list[str]:
    """A label value as stored in a HumanJudgment or dataset: one label or a list of them."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(x, str) for x in value):
        return value
    raise ValueError(f"expected a label or a list of labels, got {value!r}")


def check(c: Classification, task: ClassificationTask) -> None:
    """Raise ValueError unless the decision fits its task: same task and version, a valid
    label set (check_labels), known criterion ids, reasons where the task requires them,
    and components for the same paper and task."""
    if (c.task_id, c.task_hash) != (task.task_id, task.hash()):
        raise ValueError(f"decision is for task {(c.task_id, c.task_hash)}, not {(task.task_id, task.hash())}")
    check_labels(c.labels, task)
    if unknown := task.unknown_criteria(c.failed_criteria):
        raise ValueError(f"unknown criteria {unknown}")
    if set(c.labels) & set(task.reasons_required_for) and not c.failed_criteria:
        raise ValueError(f"labels {c.labels} require failed_criteria")
    for part in c.components:
        if part.paper_id != c.paper_id:
            raise ValueError(f"component {part.decision_id} is for paper {part.paper_id}")
        check(part, task)


def check_evidence(c: Classification, document: Document | None) -> None:
    """Raise ValueError unless the decision names the document it was given (or None for
    a metadata-only decision) and all its evidence (also per criterion) points into it."""
    from litkit import evidence

    expected = document.document_id if document else None
    if c.document_id is not None and c.document_id != expected:
        raise ValueError(f"decision names document {c.document_id}, but was given {expected}")
    spans = [*c.evidence, *(s for j in c.per_criterion for s in j.evidence)]
    if spans and c.document_id is None:
        raise ValueError("a metadata-only decision (document_id None) cannot cite evidence")
    for span in spans:
        evidence.check(span, document)
    for part in c.components:
        check_evidence(part, document)


def classify(
    papers: list[Paper],
    task: ClassificationTask,
    classifier: Classifier,
    *,
    run_id: str,
    documents: dict[str, Document] | None = None,
) -> StepResult[Classification]:
    """Classify each paper with an injected Classifier. documents: by paper_id, of kind
    task.input; a paper whose document is of another kind becomes an "input" failure. A
    paper without one is passed with document None (the classifier may decide from
    metadata, or raise). Every decision is checked: check (task rules), check_evidence, run_id."""
    documents = documents or {}
    wrong = [p for p in papers if p.paper_id in documents and documents[p.paper_id].kind != task.input]

    def validate(paper: Paper, c: Classification) -> None:
        if c.paper_id != paper.paper_id:
            raise ValueError(f"decision is for {c.paper_id}, not {paper.paper_id}")
        check(c, task)
        check_evidence(c, documents.get(paper.paper_id))

    out = run_step(
        "classify", run_id, [p for p in papers if p not in wrong],
        key=lambda p: p.paper_id,
        call=lambda p: classifier.classify(p, documents.get(p.paper_id), task),
        expect=Classification, validate=validate,
    )
    out.failures[:0] = [
        Failure(item_id=p.paper_id, stage="input", error_type="WrongDocumentKind",
                message=f"document is {documents[p.paper_id].kind}, task {task.task_id} reads {task.input}")
        for p in wrong
    ]
    return out
