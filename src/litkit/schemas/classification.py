"""Module 2, classification: one framework for title/abstract screening, full-text
screening, study type and other categorization tasks. A task supplies its own labels
and criteria; every classifier returns the same Classification type.
"""
from __future__ import annotations

import hashlib
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

from litkit.schemas.common import DocumentKind, EvidenceSpan, Extensible, Provenance


class Criterion(BaseModel):
    id: str  # stable id, e.g. "I1", "E3"; decisions cite it in failed_criteria
    kind: Literal["inclusion", "exclusion"]
    text: str


class ClassificationTask(BaseModel):
    """What to classify and how. Examples:
    abstract screening: labels include/exclude/unsure, criteria I1..En, input "abstract";
    full-text screening: same, input "fulltext", reasons_required_for ["exclude"];
    study type: labels = design codes, vocabulary e.g. "SEVCO", multi_label (a paper can be
    both a systematic review and a meta-analysis), no criteria.
    """

    task_id: str  # e.g. "abstract-screening", "fulltext-screening", "study-type"
    input: DocumentKind  # the kind of Document the task classifies
    instructions: str  # research question, background, framework (PICOS, ...) as given to classifiers
    labels: list[str] = Field(min_length=2)
    multi_label: bool = False  # a decision may carry several labels
    vocabulary: str | None = None  # set when labels are codes of a vocabulary, e.g. "SEVCO"
    label_names: dict[str, str] = {}  # code -> readable name, for coded labels
    criteria: list[Criterion] = []
    abstain_label: str | None = None  # "cannot decide" label, e.g. "unsure"; always alone, always reviewed
    reasons_required_for: list[str] = []  # labels that must cite failed_criteria, e.g. ["exclude"]

    @model_validator(mode="after")
    def _consistent(self) -> ClassificationTask:
        unknown = {self.abstain_label, *self.reasons_required_for} - {None, *self.labels}
        if unknown:
            raise ValueError(f"not among labels: {sorted(unknown)}")
        if self.reasons_required_for and not self.criteria:
            raise ValueError("reasons_required_for needs criteria to cite")
        ids = [c.id for c in self.criteria]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate criterion id")
        return self

    def hash(self) -> str:
        """Version of the task. Decisions record it so stale ones can be redone."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]

    def unknown_criteria(self, ids: list[str]) -> list[str]:
        known = {c.id for c in self.criteria}
        return [i for i in dict.fromkeys(ids) if i not in known]


class CriterionJudgment(BaseModel):
    criterion_id: str
    met: bool | None  # None = cannot tell from the available text
    evidence: list[EvidenceSpan] = []


class Classification(Extensible):
    """One classifier's decision for one paper and task. Check it against its task with
    litkit.classification.check before use."""

    decision_id: str = Field(default_factory=lambda: uuid4().hex)
    paper_id: str
    # None: decided from the paper's metadata alone (e.g. PubMed publication types),
    # without reading a document; provenance.producer says how.
    document_id: str | None
    task_id: str
    task_hash: str
    labels: list[str] = Field(min_length=1)  # exactly one unless the task is multi_label
    failed_criteria: list[str] = []  # criterion ids that make the paper ineligible
    per_criterion: list[CriterionJudgment] = []
    evidence: list[EvidenceSpan] = []
    rationale: str = ""
    confidence: float | None = Field(None, ge=0, le=1)  # low values go to human review
    # Decisions this one was combined from, e.g. reviewer A, reviewer B and a judge;
    # kept for audit and for evaluating each component.
    components: list[Classification] = []
    provenance: Provenance  # producer = classification strategy

    @property
    def label(self) -> str:
        """The label of a single-label decision."""
        if len(self.labels) != 1:
            raise ValueError(f"decision {self.decision_id} has {len(self.labels)} labels")
        return self.labels[0]
