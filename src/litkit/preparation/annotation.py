"""Annotation: sentence segmentation and entity tagging on documents. Optional input to
extraction (evidence spans) and normalization (grounding candidates)."""
from __future__ import annotations

from typing import Protocol

from litkit.schemas import Annotations, Document


class Annotator(Protocol):
    name: str  # recorded as provenance.producer so annotators can be compared

    def annotate(self, document: Document) -> Annotations: ...


# --- Shared implementations (stubs: raise NotImplementedError until written) ---------------


class PubTatorAnnotator:
    """Entities (genes, diseases, chemicals, ...) from PubTator3, located in the document."""

    name = "pubtator3"

    def annotate(self, document: Document) -> Annotations:
        raise NotImplementedError
