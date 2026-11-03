"""Human review, shared by all modules.

LitKit decides which outputs need a person (`create_review_items` -> standard
`ReviewItem` records that point at the output), checks the `HumanJudgment`s that come
back, and finalizes the result. The pipeline does everything in between: reads the
target output, paper, document and evidence by id, assigns reviewers, blinds, renders a
CSV / worksheet / web form, and turns what people filled in into HumanJudgments.

Classification has its own finalize_classification (labels, criteria, task versions);
extraction records, assertions and groundings share `finalize`, which returns a
FinalResult: a decision record the caller applies to its own data.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from litkit.classification import check, check_labels, labels_of
from litkit.compare import Comparator, normalize_text, normalized_compare
from litkit.schemas import (
    Classification,
    ClassificationTask,
    EvidenceAssertion,
    ExtractionField,
    ExtractionRecord,
    FinalClassification,
    FinalResult,
    Grounding,
    HumanJudgment,
    NormalizedConcept,
    Provenance,
    ReviewItem,
    SubjectKind,
)


def review_reasons(d: Classification, task: ClassificationTask, threshold: float) -> list[str]:
    """Why a decision needs a person; empty if it does not. Reasons: "abstain" (the task's
    abstain label), "no_confidence", "low_confidence" (below threshold)."""
    reasons = []
    if task.abstain_label in d.labels:
        reasons.append("abstain")
    if d.confidence is None:
        reasons.append("no_confidence")
    elif d.confidence < threshold:
        reasons.append("low_confidence")
    return reasons


def select_for_review(
    decisions: list[Classification], task: ClassificationTask, threshold: float
) -> list[Classification]:
    """Decisions a person must check (review_reasons not empty)."""
    return [d for d in decisions if review_reasons(d, task, threshold)]


def _confidence_reasons(confidence: float | None, threshold: float | None) -> list[str]:
    if threshold is None:
        raise ValueError("a confidence threshold is needed to select extraction records and assertions")
    if confidence is None:
        return ["no_confidence"]
    return ["low_confidence"] if confidence < threshold else []


def _subject(output: Any) -> tuple[SubjectKind, str, str, str | None]:
    """(kind, target_id, subject_key, document_id) of a reviewable output."""
    if isinstance(output, ExtractionRecord):
        return "extraction", output.record_id, output.field, output.document_id
    if isinstance(output, EvidenceAssertion):
        return "assertion", output.assertion_id, output.assertion_id, output.evidence[0].document_id
    if isinstance(output, Grounding):
        return "grounding", output.grounding_id, output.mention_id, output.document_id
    raise TypeError(f"cannot review a {type(output).__name__}")


def create_review_items(
    outputs: list[Any], task: ClassificationTask | None = None, threshold: float | None = None
) -> list[ReviewItem]:
    """One ReviewItem per output that needs a person, pointing at it. Reasons:
    classifications (need the task): review_reasons; extraction records and assertions:
    "no_confidence" / "low_confidence"; groundings: "unresolved" (no concept selected).
    Items are references: the pipeline loads what to show by id. Items a pipeline adds
    itself (e.g. a random spot check) use reason "sampled"."""
    items = []
    for o in outputs:
        if isinstance(o, Classification):
            if task is None or threshold is None:
                raise ValueError("classification items need the task and a threshold")
            check(o, task)
            kind, target, key, doc, ctx = "classification", o.decision_id, task.task_id, o.document_id, o.task_hash
            reasons = review_reasons(o, task, threshold)
        else:
            kind, target, key, doc = _subject(o)
            ctx = None
            reasons = (["unresolved"] if o.selected is None else []) if kind == "grounding" \
                else _confidence_reasons(o.confidence, threshold)
        if reasons:
            items.append(ReviewItem(item_id=f"{kind}:{key}:{target}", subject_kind=kind, target_id=target,
                                    paper_id=o.paper_id, document_id=doc, subject_key=key, context_hash=ctx,
                                    reason=reasons))
    return items


def stale(decisions: list[Classification], task: ClassificationTask) -> list[Classification]:
    """Decisions made under an older version of the task; candidates for redoing."""
    current = task.hash()
    return [d for d in decisions if d.task_hash != current]


def export_queue(*args, **kwargs) -> None:
    """Deprecated: LitKit does not write review files. Use create_review_items; the
    pipeline renders the items (CSV, worksheet, web UI)."""
    warnings.warn("export_queue is deprecated; use create_review_items", DeprecationWarning, stacklevel=2)
    raise NotImplementedError("use create_review_items; rendering review files is the pipeline's job")


def import_judgments(path: Path, *args, **kwargs) -> list[HumanJudgment]:
    """Deprecated: LitKit does not read review files. The pipeline builds HumanJudgments
    from what reviewers filled in; finalize_classification checks them."""
    warnings.warn("import_judgments is deprecated; build HumanJudgments in the pipeline", DeprecationWarning, stacklevel=2)
    raise NotImplementedError("reading review files is the pipeline's job")


def _labels(h: HumanJudgment, decision: Classification) -> tuple[str, ...] | None:
    """The labels a judgment stands for (sorted): accepting keeps the model's labels;
    None for a rejection without a replacement."""
    if h.action == "accept":
        return tuple(sorted(decision.labels))
    return None if h.value is None else tuple(sorted(labels_of(h.value)))


def _check_judgment(h: HumanJudgment, decision: Classification, task: ClassificationTask) -> None:
    expected = ("classification", decision.paper_id, task.task_id, task.hash())
    got = (h.subject_kind, h.paper_id, h.subject_key, h.context_hash)
    if got != expected:
        raise ValueError(f"judgment {h.judgment_id} is for {got}, expected {expected}")
    if h.value is not None:
        try:
            check_labels(labels_of(h.value), task)
        except ValueError as e:
            raise ValueError(f"judgment {h.judgment_id}: {e}") from None
    if unknown := task.unknown_criteria(h.failed_criteria):
        raise ValueError(f"judgment {h.judgment_id} cites unknown criteria {unknown}")


def finalize_classification(
    decision: Classification,
    humans: list[HumanJudgment],
    adjudication: HumanJudgment | None,
    task: ClassificationTask,
    threshold: float,
    run_id: str,
) -> FinalClassification | None:
    """The authoritative labels, or None while still pending.

    Precedence: adjudication > agreeing reviewers > model. The model decides alone only
    if it was not routed to review (select_for_review). A human abstain label means
    pending, never final. Raises ValueError for judgments on another paper, task or task
    version, label sets that break the task's rule (check_labels), unknown criteria, or a
    final label that requires reasons but has none.
    """
    check(decision, task)
    for h in [*humans, *([adjudication] if adjudication else [])]:
        _check_judgment(h, decision, task)

    def pending(labels: tuple[str, ...] | None) -> bool:
        return labels is None or task.abstain_label in labels

    def final(labels: tuple[str, ...], basis, used: list[HumanJudgment], reasons: list[str]) -> FinalClassification:
        check_labels(list(labels), task)
        if set(labels) & set(task.reasons_required_for) and not reasons:
            raise ValueError(f"final labels {list(labels)} for {decision.paper_id} require failed_criteria")
        return FinalClassification(
            paper_id=decision.paper_id,
            task_id=task.task_id,
            task_hash=decision.task_hash,
            labels=list(labels),
            basis=basis,
            source_decision_id=decision.decision_id,
            source_judgment_ids=[h.judgment_id for h in used],
            failed_criteria=reasons,
            provenance=Provenance(producer="review.finalize_classification", run_id=run_id),
        )

    if adjudication is not None:
        labels = _labels(adjudication, decision)
        if pending(labels):
            return None
        reasons = adjudication.failed_criteria or (decision.failed_criteria if adjudication.action == "accept" else [])
        return final(labels, "adjudicated", [*humans, adjudication], reasons)
    if humans:
        votes = {_labels(h, decision) for h in humans}
        if len(votes) == 1 and not pending(labels := votes.pop()):
            reasons = list(dict.fromkeys(c for h in humans for c in h.failed_criteria))
            if not reasons and all(h.action == "accept" for h in humans):
                reasons = decision.failed_criteria
            return final(labels, "human", humans, reasons)
        return None  # disagreement, rejection or abstain: needs adjudication
    if select_for_review([decision], task, threshold):
        return None  # waiting for human review
    return final(tuple(sorted(decision.labels)), "model-auto", [], decision.failed_criteria)


# --- Extraction records, assertions, groundings ------------------------------------


def _assertion_key(a: dict) -> tuple:
    """Two assertions agree when subject and object wording, predicate and polarity agree."""
    try:
        return (normalize_text(a["subject"]["text"]), a["predicate"], normalize_text(a["object"]["text"]),
                bool(a.get("negated", False)))
    except (KeyError, TypeError):
        return (repr(sorted(a.items())) if isinstance(a, dict) else repr(a),)


def _concept_key(c: NormalizedConcept | None) -> tuple | None:
    return None if c is None else (c.vocabulary, c.concept_id)


def _human_value(kind: SubjectKind, value: Any, output: Any) -> Any:
    """A reviewer's corrected value in the kind's terms."""
    if kind == "assertion":
        if not isinstance(value, dict):
            raise ValueError("a corrected assertion is a JSON object; reject drops an assertion")
        return value
    if kind == "grounding" and value is not None:
        concept = NormalizedConcept.model_validate(value)
        if _concept_key(concept) not in {_concept_key(c) for c in output.candidates} and concept.source is None:
            concept = concept.model_copy(update={"source": "human"})  # becomes a candidate when applied
        return concept
    return value  # extraction: the value; None = not reported. grounding None: no suitable concept


def _model_value(kind: SubjectKind, output: Any) -> Any:
    if kind == "extraction":
        return output.value
    if kind == "assertion":
        return output.model_dump(mode="json")
    return output.selected


def _same(kind: SubjectKind, a: Any, b: Any, compare: Comparator | None, field: ExtractionField | None) -> bool:
    f = field if kind == "extraction" else None
    if compare is not None:
        return compare(a, b, f)
    if kind == "extraction":
        return normalized_compare(a, b, f)
    if kind == "assertion":
        return _assertion_key(a) == _assertion_key(b)
    return _concept_key(a) == _concept_key(b)


def _json(kind: SubjectKind, value: Any) -> Any:
    return value.model_dump(mode="json") if isinstance(value, NormalizedConcept) else value


def finalize(
    output: ExtractionRecord | EvidenceAssertion | Grounding,
    judgments: list[HumanJudgment],
    *,
    review_required: bool,
    run_id: str,
    adjudication: HumanJudgment | None = None,
    compare: Comparator | None = None,
    field: ExtractionField | None = None,
) -> FinalResult | None:
    """The reviewed outcome of one extraction record, assertion or grounding, or None
    while it is pending.

    - adjudication given: it decides (accept / correct / reject); an abstaining
      adjudicator leaves the output pending.
    - no judgments: the model output stands, unless review_required (a ReviewItem was
      created and nobody has answered yet): pending.
    - judgments: at least two different reviewers must agree (same action; for corrections,
      values equal under `compare`); fewer reviewers, any abstention or any disagreement:
      pending, waiting for an adjudicator. A single-reviewer workflow passes that reviewer
      as the adjudication.

    A correction equal to the model's value counts as accepting it. Independent judgments
    (no target_id) count as corrections with their value. compare(a, b, field) decides
    equality; defaults: normalized_compare for extraction values, subject / predicate /
    object / polarity for assertions, (vocabulary, concept_id) for concepts. field: the
    record's ExtractionField, passed to compare for extraction records so a comparator can
    use the field's type, unit or categories (None for assertions and groundings).

    Applying a grounding result: a corrected concept that was not a candidate comes back
    with source "human"; add it to the Grounding's candidates before making it selected,
    so the grounding still passes check_grounding.
    """
    kind, target_id, subject_key, _ = _subject(output)
    if field is not None and (kind != "extraction" or field.name != output.field):
        raise ValueError(f"field {field.name!r} is not the field of this {kind}")
    for h in [*judgments, *([adjudication] if adjudication else [])]:
        got = (h.subject_kind, h.paper_id, h.subject_key)
        if got != (kind, output.paper_id, subject_key) or h.target_id not in (None, target_id):
            raise ValueError(f"judgment {h.judgment_id} is for {got} / {h.target_id}, not this {kind} {target_id}")
    reviewers = [h.reviewer for h in judgments]
    if len(set(reviewers)) != len(reviewers):
        raise ValueError(f"one reviewer judged twice: {reviewers}")
    model_value = _model_value(kind, output)

    def decision(h: HumanJudgment) -> tuple[str, Any] | None:
        if h.action == "abstain":
            return None
        if h.action in ("accept", "reject"):
            return h.action, None
        value = _human_value(kind, h.value, output)
        return ("accept", None) if _same(kind, model_value, value, compare, field) else ("correct", value)

    def final(d: tuple[str, Any], basis: str, used: list[HumanJudgment]) -> FinalResult:
        action, value = d
        result = {"accept": "accepted", "correct": "corrected", "reject": "rejected"}[action]
        final_value = None if action == "reject" else _json(kind, model_value if action == "accept" else value)
        return FinalResult(kind=kind, paper_id=output.paper_id, target_id=target_id, result=result,
                           value=final_value, basis=basis, judgments=[h.judgment_id for h in used],
                           provenance=Provenance(producer="review.finalize", run_id=run_id))

    if adjudication is not None:
        d = decision(adjudication)
        return None if d is None else final(d, "adjudicator", [*judgments, adjudication])
    if not judgments:
        return None if review_required else final(("accept", None), "model", [])
    if len(judgments) < 2:
        return None
    decisions = [decision(h) for h in judgments]
    if any(d is None for d in decisions) or len({d[0] for d in decisions}) != 1:
        return None
    first = decisions[0]
    if first[0] == "correct" and not all(_same(kind, first[1], d[1], compare, field) for d in decisions[1:]):
        return None
    return final(first, "reviewer_consensus", judgments)
