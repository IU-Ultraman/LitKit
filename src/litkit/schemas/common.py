"""Types every module uses: provenance, papers, documents and evidence.

Owner: core. Changes here affect all modules and all pipelines.

Extensions: domain records that cross pipelines carry `extensions`, a dict keyed by
pipeline name (e.g. {"ad-kg": {...}}). LitKit never reads it; a pipeline keeps its own
fields there instead of the contract growing a field per pipeline. A field moves into
the contract once two pipelines need it.
"""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "0.1"

DocumentKind = Literal["abstract", "fulltext"]


class Provenance(BaseModel):
    """Who produced a record, and from what. Attached to every generated record."""

    producer: str  # component / strategy name, e.g. "per-criterion", "grobid"
    model: str | None = None  # LLM id; None for non-LLM producers
    model_params: dict[str, Any] = {}  # temperature, max tokens, provider, ...
    prompt_version: str | None = None
    code_revision: str | None = None  # git commit of the producing code
    input_hash: str | None = None  # hash of the input artifact / document
    run_id: str
    schema_version: str = SCHEMA_VERSION  # LitKit contract version the record was written with
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class Extensible(BaseModel):
    extensions: dict[str, Any] = Field(default_factory=dict)  # pipeline-specific fields, by pipeline name


class Paper(Extensible):
    paper_id: str
    title: str
    abstract: str | None = None
    authors: list[str] = []
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    ids: dict[str, str] = {}  # other identifiers, e.g. {"arxiv": "...", "ieee": "...", "covidence": "..."}
    year: int | None = None
    journal: str | None = None
    source: str | None = None  # database the record came from, e.g. "pubmed"


# --- Documents -------------------------------------------------------------------
# One canonical text. Sections, paragraphs, sentences, citation markers and evidence
# spans are offset ranges into Document.text.


class Sentence(BaseModel):
    id: str  # unique within the document; evidence cites it
    start: int = Field(ge=0)
    end: int


class Paragraph(BaseModel):
    id: str
    kind: Literal["paragraph", "abstract", "title", "table_row", "caption"] = "paragraph"
    start: int = Field(ge=0)
    end: int
    sentences: list[Sentence] = []  # empty until the document is segmented
    table_id: str | None = None  # rows and caption of one table share it


class Section(BaseModel):
    id: str
    title: str = ""
    kind: Literal["title", "abstract", "body", "table", "back", "supplement"] = "body"
    paragraphs: list[Paragraph] = []
    artifact_sha256: str | None = None  # file it came from when not the main file (supplements)


class Reference(BaseModel):
    """One bibliography entry of a document."""

    ref_id: str
    raw: str = ""
    title: str = ""
    year: str = ""
    pmid: str | None = None
    doi: str | None = None
    pmcid: str | None = None


class CitationMarker(BaseModel):
    """An in-text citation, e.g. "[12]" or "(Smith 2020)", and the references it points to.
    sentence_id, when given, is the sentence that contains the marker (checked)."""

    marker: str
    start: int = Field(ge=0)
    end: int
    ref_ids: list[str]
    sentence_id: str | None = None


class Document(Extensible):
    """Text the downstream modules work on. Offsets refer to `text`, so a new parse (other
    file or parser version) is a new document_id. A full text records its parser version,
    and the raw file's sha256 when the file was kept."""

    document_id: str
    paper_id: str
    kind: DocumentKind
    title: str = ""
    text: str
    sections: list[Section]
    citations: list[CitationMarker] = []
    references: list[Reference] = []
    parser: str  # e.g. "search-record", "jats", "grobid"
    parser_version: str | None = None
    source_sha256: str | None = None
    licence: str | None = None  # licence of the text, as stated by the source
    provenance: Provenance

    @model_validator(mode="after")
    def _consistent(self) -> Document:
        if self.kind == "fulltext" and not self.parser_version:
            raise ValueError("a fulltext Document requires parser_version")
        n, ids = len(self.text), []
        for s in self.sections:
            ids.append(s.id)
            for p in s.paragraphs:
                ids.append(p.id)
                if not 0 <= p.start <= p.end <= n:
                    raise ValueError(f"paragraph {p.id} {p.start}-{p.end} is outside the text ({n} chars)")
                for t in p.sentences:
                    ids.append(t.id)
                    if not p.start <= t.start <= t.end <= p.end:
                        raise ValueError(f"sentence {t.id} {t.start}-{t.end} is outside paragraph {p.id}")
        if len(set(ids)) != len(ids):
            raise ValueError("section, paragraph and sentence ids must be unique within a document")
        refs = {r.ref_id for r in self.references}
        sentences = {t.id: t for _, _, t in self.sentences()}
        for c in self.citations:
            if not 0 <= c.start <= c.end <= n:
                raise ValueError(f"citation marker {c.marker!r} {c.start}-{c.end} is outside the text")
            if missing := [r for r in c.ref_ids if r not in refs]:
                raise ValueError(f"citation marker {c.marker!r} points to unknown references {missing}")
            if c.sentence_id is not None:
                t = sentences.get(c.sentence_id)
                if t is None:
                    raise ValueError(f"citation marker {c.marker!r} names unknown sentence {c.sentence_id}")
                if not t.start <= c.start <= c.end <= t.end:
                    raise ValueError(
                        f"citation marker {c.marker!r} {c.start}-{c.end} is not inside its sentence "
                        f"{c.sentence_id} ({t.start}-{t.end})"
                    )
        return self

    def paragraphs(self):
        for s in self.sections:
            for p in s.paragraphs:
                yield s, p

    def sentences(self):
        for s, p in self.paragraphs():
            for t in p.sentences:
                yield s, p, t

    def sentence_ids_for(self, start: int, end: int) -> list[str]:
        """Ids of the sentences the range [start, end) overlaps, in document order. This
        is the rule EvidenceSpan.sentence_ids must follow (litkit.evidence.check)."""
        return [t.id for _, _, t in self.sentences() if t.start < end and start < t.end]

    @classmethod
    def from_abstract(cls, paper: Paper, provenance: Provenance) -> Document:
        """Abstract-stage document from a search record; title only if no abstract.
        The id includes a hash of the text, so a revised abstract is a new document."""
        text = paper.title
        sections = [Section(id="title", kind="title", paragraphs=[Paragraph(id="title.p1", kind="title", start=0, end=len(text))])]
        if paper.abstract:
            start = len(text) + 2
            text = f"{text}\n\n{paper.abstract}"
            sections.append(Section(id="abstract", title="Abstract", kind="abstract",
                                    paragraphs=[Paragraph(id="abstract.p1", kind="abstract", start=start, end=len(text))]))
        digest = hashlib.sha256(text.encode()).hexdigest()
        return cls(
            document_id=f"{paper.paper_id}:abstract:{digest[:12]}",
            paper_id=paper.paper_id,
            kind="abstract",
            title=paper.title,
            text=text,
            sections=sections,
            parser="search-record",
            source_sha256=digest,
            provenance=provenance,
        )


class EvidenceSpan(BaseModel):
    """A located piece of a document. Produced by code (litkit.evidence.locate), never by
    an LLM. text is Document.text[start:end]; sentence_ids are the sentences the span
    overlaps (Document.sentence_ids_for), empty when the document is not segmented.
    litkit.evidence.check verifies both against the document."""

    document_id: str
    start: int = Field(ge=0)
    end: int
    text: str
    sentence_ids: list[str] = []

    @model_validator(mode="after")
    def _offsets_fit_text(self) -> EvidenceSpan:
        if self.end - self.start != len(self.text):
            raise ValueError(
                f"span {self.start}-{self.end} has length {self.end - self.start}, text has {len(self.text)}"
            )
        return self


class SearchLead(BaseModel):
    """Something found during any step (or by a person) that could widen the search: a new
    keyword, a synonym of a concept, a paper, a cited reference, a database query. Steps
    return leads in StepResult.leads; the pipeline decides which a person accepts, and
    preparation turns accepted ones into new queries or candidate papers.

    kind: "keyword" (value = term), "synonym" (value = term, related_to = the concept id or
    term it is a synonym of), "paper" / "reference" (value = DOI / PMID / other id, paper =
    the record when resolved; reference = cited by found_in), "query" (value = query text,
    related_to = the database it is for)."""

    kind: Literal["keyword", "synonym", "paper", "reference", "query"]
    value: str
    related_to: str | None = None
    paper: Paper | None = None
    found_in: str | None = None  # paper_id where it was found
    evidence: list[EvidenceSpan] = []
    origin: str  # e.g. "snowball", "classification", "extraction", "normalization", "human"
    status: Literal["proposed", "accepted", "rejected"] = "proposed"
    provenance: Provenance
