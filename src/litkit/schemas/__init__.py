"""Shared data contracts. Modules and pipelines exchange these types only.

One file per module, so each has a clear owner; import from here:

    from litkit.schemas import Paper, Document, Classification
"""
from litkit.schemas.classification import (
    Classification,
    ClassificationTask,
    Criterion,
    CriterionJudgment,
)
from litkit.schemas.common import (
    SCHEMA_VERSION,
    CitationMarker,
    Document,
    DocumentKind,
    EvidenceSpan,
    Paper,
    Paragraph,
    Provenance,
    Reference,
    SearchLead,
    Section,
    Sentence,
)
from litkit.schemas.extraction import (
    EvidenceAssertion,
    ExtractionField,
    ExtractionForm,
    ExtractionRecord,
    Qualifiers,
)
from litkit.schemas.normalization import (
    ConceptMention,
    Grounding,
    NormalizationLabel,
    NormalizedConcept,
)
from litkit.schemas.preparation import (
    Annotations,
    Artifact,
    ArtifactFormat,
    Citation,
    DedupResult,
    Entity,
    RetrievalAttempt,
    RetrievalResult,
    SearchResult,
    SearchRun,
)
from litkit.schemas.review import FinalClassification, FinalResult, HumanJudgment, ReviewItem, SubjectKind

__all__ = [
    "SCHEMA_VERSION",
    "Annotations",
    "Artifact",
    "ArtifactFormat",
    "Citation",
    "CitationMarker",
    "Classification",
    "ClassificationTask",
    "ConceptMention",
    "Criterion",
    "CriterionJudgment",
    "DedupResult",
    "Document",
    "DocumentKind",
    "Entity",
    "EvidenceAssertion",
    "EvidenceSpan",
    "ExtractionField",
    "ExtractionForm",
    "ExtractionRecord",
    "FinalClassification",
    "FinalResult",
    "Grounding",
    "HumanJudgment",
    "NormalizationLabel",
    "NormalizedConcept",
    "Paper",
    "Paragraph",
    "Provenance",
    "Qualifiers",
    "Reference",
    "RetrievalAttempt",
    "RetrievalResult",
    "ReviewItem",
    "SearchLead",
    "SearchResult",
    "SearchRun",
    "Section",
    "Sentence",
    "SubjectKind",
]
