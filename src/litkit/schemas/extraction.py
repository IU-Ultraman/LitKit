"""Module 3, information extraction: review-specific extraction forms and findings
(evidence assertions), each value backed by evidence located in the source text.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from litkit.schemas.common import EvidenceSpan, Extensible, Provenance
from litkit.schemas.normalization import ConceptMention


class ExtractionField(BaseModel):
    name: str  # stable key, e.g. "sample_size"
    label: str = ""  # readable name shown to reviewers
    description: str
    type: Literal["text", "number", "boolean", "category", "list"] = "text"
    categories: list[str] = []
    required: bool = False
    # "one": at most one record per document (a list-valued field is still one record
    # whose value is the list). "many": one record per independent occurrence, e.g. an
    # effect estimate at 6 and at 12 months.
    cardinality: Literal["one", "many"] = "one"


class ExtractionForm(BaseModel):
    """The data elements a study extracts. Drafted (by a person or a FormDesigner),
    edited, then confirmed; extraction only runs on a confirmed form."""

    form_id: str
    version: int = Field(ge=1)
    status: Literal["draft", "confirmed"] = "draft"
    fields: list[ExtractionField]

    @model_validator(mode="after")
    def _unique_fields(self) -> ExtractionForm:
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("duplicate field name")
        return self


class ExtractionRecord(Extensible):
    """One occurrence of a form field in one document: a value with its evidence, or the
    explicit statement that the document does not report it (status "not_reported", value
    None). A failed extraction is not a record; it is a step Failure."""

    record_id: str
    paper_id: str
    document_id: str
    form_id: str
    form_version: int
    field: str
    status: Literal["reported", "not_reported"] = "reported"
    value: str | float | bool | list[str] | None  # None exactly when not_reported
    # What tells this occurrence apart from others of the same field, e.g.
    # {"timepoint": "12 months", "arm": "placebo"} or {"table_row": "t2.p4"}.
    occurrence: dict[str, str] = {}
    evidence: list[EvidenceSpan] = []
    confidence: float | None = Field(None, ge=0, le=1)  # low values go to human review
    components: list[ExtractionRecord] = []  # e.g. extractor A, extractor B, judge
    provenance: Provenance

    @model_validator(mode="after")
    def _value_matches_status(self) -> ExtractionRecord:
        if (self.value is None) != (self.status == "not_reported"):
            raise ValueError(f"status {self.status!r} with value {self.value!r}: a value is None exactly when not_reported")
        return self


class Qualifiers(BaseModel):
    """Optional detail of an assertion; leave unused fields empty.

    Draft v0: the field set is to be confirmed by the extraction owner and the pipelines using it.
    """

    population: str | None = None
    intervention: str | None = None  # or exposure
    comparator: str | None = None
    outcome: str | None = None
    direction: Literal["increase", "decrease", "no-effect", "mixed"] | None = None
    effect_measure: str | None = None  # e.g. "HR", "OR", "RR", "mean difference"
    effect_value: float | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None
    p_value: float | None = None
    unit: str | None = None
    time_window: str | None = None
    adjusted_for: list[str] = []


class EvidenceAssertion(Extensible):
    """A finding stated in a paper: subject, predicate, object and polarity (negated),
    with its evidence. Pipeline-specific detail (e.g. certainty levels, claim kind) goes
    in extensions."""

    assertion_id: str
    paper_id: str
    subject: ConceptMention
    predicate: str
    object: ConceptMention
    # True only when the paper explicitly states the relation does not hold
    # ("X was not associated with Y"); a missing or unclear result is not a negation.
    negated: bool = False
    evidence: list[EvidenceSpan] = Field(min_length=1)
    qualifiers: Qualifiers = Qualifiers()
    verification: Literal["unverified", "verified", "rejected"] = "unverified"
    confidence: float | None = Field(None, ge=0, le=1)
    provenance: Provenance
