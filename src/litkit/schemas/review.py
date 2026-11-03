"""Human review, shared by all modules: one record type for a person's judgment on any
output (classification, extraction, grounding, assertion), whether made to build a
development set, as gold for evaluation, or to correct outputs in real use.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, JsonValue, model_validator

from litkit.schemas.common import EvidenceSpan, Extensible, Provenance

SubjectKind = Literal["classification", "extraction", "grounding", "assertion"]


class HumanJudgment(Extensible):
    """What one person decided about one subject.

    subject_key names the subject within the paper: the task_id (classification), the
    form field name (extraction), the mention_id (grounding) or the assertion_id.
    value: a label (or a list of labels for a multi-label task), an extracted value (None
    = not reported), a corrected assertion, a concept (None = no suitable concept).

    action, when a model output is reviewed (target_id set): accept, correct (value), reject
    (the output should not exist), or abstain (the reviewer cannot decide; escalates, is
    never read as a rejection). An independent judgment (no target_id) has no action, or
    abstain.
    """

    judgment_id: str = Field(default_factory=lambda: uuid4().hex)
    reviewer: str  # "final" marks an adjudicated / consensus decision in a dataset
    purpose: Literal["annotation", "evaluation", "correction"]
    subject_kind: SubjectKind
    paper_id: str
    subject_key: str
    context_hash: str | None = None  # task_hash / form version the judgment was made under
    target_id: str | None = None  # the model output reviewed; None = independent judgment
    action: Literal["accept", "correct", "reject", "abstain"] | None = None
    value: Any = None
    failed_criteria: list[str] = []  # classification only: criterion ids behind the label
    evidence: list[EvidenceSpan] = []
    saw_model_output: bool  # needed to measure model-induced bias
    notes: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @model_validator(mode="after")
    def _consistent(self) -> HumanJudgment:
        if self.target_id is not None and self.action is None:
            raise ValueError("a judgment on a target_id needs an action")
        if self.target_id is None and self.action in ("accept", "correct", "reject"):
            raise ValueError(f"action {self.action!r} needs the target_id it is about")
        if self.action == "abstain" and self.value is not None:
            raise ValueError("an abstention carries no value")
        if self.failed_criteria and self.subject_kind != "classification":
            raise ValueError("failed_criteria only apply to classification")
        if self.action == "reject" and self.value is not None:
            raise ValueError("a rejection carries no value")
        return self


class ReviewItem(Extensible):
    """One output queued for a person: a reference, not a copy. The pipeline loads the
    target output, paper, document and evidence by id and decides how to show it
    (reviewer assignment, blinding, CSV / worksheet / web form); the answer comes back
    as HumanJudgments with subject_kind, paper_id, subject_key and target_id from here.

    reason: why it is queued, e.g. "abstain", "low_confidence", "no_confidence",
    "disagreement", "sampled" (spot check); several may apply.
    """

    item_id: str
    subject_kind: SubjectKind
    target_id: str  # output_id of the reviewed output (decision_id, record_id, ...)
    paper_id: str
    document_id: str | None
    subject_key: str  # task_id / field / mention_id / assertion_id, as in HumanJudgment
    context_hash: str | None = None  # task_hash / form version of the target
    reason: list[str] = Field(min_length=1)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class FinalResult(BaseModel):
    """The outcome of reviewing one extraction record, assertion or grounding: a decision
    record next to the model output, not a replacement for it. The caller applies it to
    its own data; LitKit keeps output, decision and judgments linked by id.

    value: extraction: the final value (None = not reported); assertion: the assertion
    (JSON); grounding: the selected concept (JSON; None = no suitable concept). None when
    the result is "rejected".

    Applying a corrected grounding: a concept no tool proposed comes back with source
    "human"; add it to Grounding.candidates first, then set it as selected (selected must
    be one of the candidates)."""

    kind: SubjectKind
    paper_id: str
    target_id: str  # the reviewed output: record_id / assertion_id / grounding_id
    result: Literal["accepted", "corrected", "rejected"]
    value: JsonValue = None
    basis: Literal["model", "reviewer_consensus", "adjudicator"]
    judgments: list[str] = []  # judgment_ids the result rests on
    provenance: Provenance


class FinalClassification(BaseModel):
    """The one authoritative classification downstream steps consume. It names the
    model decision and the human judgments it was based on."""

    paper_id: str
    task_id: str
    task_hash: str
    labels: list[str] = Field(min_length=1)
    basis: Literal["model-auto", "human", "adjudicated"]
    source_decision_id: str
    source_judgment_ids: list[str] = []
    failed_criteria: list[str] = []
    provenance: Provenance  # created_at = when the decision became final
