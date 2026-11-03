"""Module 4, normalization: map mentions to ontology concepts or an existing taxonomy."""
from __future__ import annotations

from pydantic import BaseModel, model_validator

from litkit.schemas.common import EvidenceSpan, Extensible, Provenance


class NormalizedConcept(BaseModel):
    vocabulary: str  # e.g. "MONDO", "HGNC", "OMOP", a review-specific taxonomy
    concept_id: str
    concept_name: str
    score: float | None = None
    # Where the candidate came from, e.g. "oak:sqlite:mondo", "bioportal". A concept a
    # reviewer picks that no tool proposed is added as a candidate with source "human".
    source: str | None = None


class Grounding(Extensible):
    grounding_id: str
    paper_id: str
    document_id: str | None = None  # the mention's document; None for a mention from metadata
    mention_id: str
    # In rank order, best first, as the normalizer ranked them; evaluation's top-k takes
    # the first k. NormalizedConcept.score is informative and never used to re-rank.
    candidates: list[NormalizedConcept] = []
    selected: NormalizedConcept | None = None  # one of candidates, or None = none is good enough
    provenance: Provenance


class ConceptMention(BaseModel):
    """Text to normalize, with where it occurs, so the same string in different contexts
    is not silently merged."""

    mention_id: str
    text: str
    span: EvidenceSpan | None = None
    type: str | None = None  # e.g. "condition", "drug"
    grounding: Grounding | None = None  # filled by normalization


class NormalizationLabel(BaseModel):
    """Human-assigned concepts for one mention, the gold standard for normalization.
    mention_id aligns it with the Grounding predicted for the same mention."""

    mention_id: str
    paper_id: str
    mention: str  # text as it appears in the paper
    span: EvidenceSpan | None = None  # where, if the dataset has the document
    context: str | None = None  # the sentence containing the mention, if there is no span
    type: str | None = None
    concepts: list[NormalizedConcept]  # every acceptable answer; empty = none suitable
    annotator: str

    @model_validator(mode="after")
    def _locatable(self) -> NormalizationLabel:
        if self.span is None and not self.context:
            raise ValueError("a normalization label needs a span or a context sentence")
        if self.span is not None and self.span.text != self.mention:
            raise ValueError(f"span text {self.span.text!r} differs from mention {self.mention!r}")
        if self.context is not None and self.mention not in self.context:
            raise ValueError(f"mention {self.mention!r} is not in its context")
        return self
