"""Module 4, normalization: ground mentions to ontology concepts or an existing taxonomy."""
from __future__ import annotations

from typing import Protocol

from litkit.results import StepResult, WithLeads, run_step
from litkit.schemas import ConceptMention, Document, Grounding


class Normalizer(Protocol):
    # Vocabularies its candidates come from, e.g. {"MONDO"}, or {"UBERON", "GO", "MONDO"}
    # for a normalizer that searches several ontologies by mention type.
    vocabularies: set[str]

    def normalize(self, mention: ConceptMention, document: Document | None) -> Grounding | WithLeads[Grounding]:
        """Ranked candidates and a selected concept (one of the candidates), or
        selected=None when no candidate is good enough. document gives context to tell
        homonyms apart. Synonyms met on the way can come back as leads (WithLeads)."""
        ...


def check_grounding(
    g: Grounding,
    mention: ConceptMention,
    vocabularies: set[str] | None = None,
    document: Document | None = None,
) -> None:
    """Raise ValueError unless the grounding is for this mention (and its document, when the
    mention has a location), belongs to the given document's paper and names that
    document (when a document is given), its candidates are
    distinct (and from `vocabularies`, when given), and the selected concept is one of
    them. A concept a reviewer picks that no tool proposed is added as a candidate with
    source "human" first."""
    if g.mention_id != mention.mention_id:
        raise ValueError(f"grounding is for mention {g.mention_id}, not {mention.mention_id}")
    if mention.span is not None and g.document_id != mention.span.document_id:
        raise ValueError(f"grounding names document {g.document_id}, the mention is in {mention.span.document_id}")
    if document is not None:
        if g.paper_id != document.paper_id:
            raise ValueError(f"grounding is for paper {g.paper_id}, its document {document.document_id} "
                             f"is of paper {document.paper_id}")
        if g.document_id is not None and g.document_id != document.document_id:
            raise ValueError(f"grounding names document {g.document_id}, not {document.document_id}")
    keys = [(c.vocabulary, c.concept_id) for c in g.candidates]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate candidate concepts")
    if vocabularies is not None and (other := {c.vocabulary for c in g.candidates} - vocabularies):
        raise ValueError(f"candidates from vocabularies {sorted(other)} outside {sorted(vocabularies)}")
    if g.selected is not None and (g.selected.vocabulary, g.selected.concept_id) not in keys:
        raise ValueError(f"selected concept {g.selected.concept_id} is not among the candidates")


def normalize(
    mentions: list[ConceptMention],
    normalizer: Normalizer,
    *,
    run_id: str,
    documents: dict[str, Document] | None = None,
) -> StepResult[Grounding]:
    """Ground each mention with an injected Normalizer. documents: by document_id; a
    mention with a span gets its document as context. Every grounding is checked with
    check_grounding against the normalizer's vocabularies and, when known, the document."""
    documents = documents or {}

    def doc(m: ConceptMention) -> Document | None:
        return documents.get(m.span.document_id) if m.span else None

    return run_step(
        "normalize", run_id, mentions,
        key=lambda m: m.mention_id,
        call=lambda m: normalizer.normalize(m, doc(m)),
        expect=Grounding,
        validate=lambda m, g: check_grounding(g, m, set(normalizer.vocabularies), doc(m)),
    )


# --- Shared implementations (stubs: raise NotImplementedError until written) ---------------


class OLSNormalizer:
    """EBI Ontology Lookup Service search, restricted to the given ontologies (e.g. MONDO, CHEBI)."""

    def __init__(self, vocabularies: set[str]):
        self.vocabularies = set(vocabularies)

    def normalize(self, mention: ConceptMention, document: Document | None) -> Grounding:
        raise NotImplementedError
