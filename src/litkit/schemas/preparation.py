"""Module 1, literature search and preparation: search runs, deduplication, citations,
retrieval of full texts and supplementary files, annotations, and search expansion leads.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator

from litkit.schemas.common import EvidenceSpan, Extensible, Paper, Provenance

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

# --- Search ------------------------------------------------------------------


class SearchRun(Extensible):
    """One query run against one database: the search strategy PRISMA reports."""

    source: str  # e.g. "pubmed", "embase"
    query: str  # exactly as sent to the database
    date_from: date | None = None  # publication date limits applied outside the query
    date_to: date | None = None
    filters: dict[str, str] = {}  # other limits outside the query, e.g. {"language": "en"}
    run_at: date | datetime  # when the search ran; for imported searches, the original date
    n_results: int  # hits reported by the database; may exceed len(paper_ids) if capped
    paper_ids: list[str]  # records retrieved, before deduplication
    provenance: Provenance

    @field_validator("date_from", "date_to", mode="before")
    @classmethod
    def _date_only(cls, v: object) -> object:
        """A date limit is a day: YYYY-MM-DD, never a datetime (it would be cut to its date)."""
        if isinstance(v, datetime) or (isinstance(v, str) and not _ISO_DATE.fullmatch(v)):
            raise ValueError(f"expected a date as YYYY-MM-DD, got {v!r}")
        return v

    @field_validator("run_at", mode="before")
    @classmethod
    def _keep_time_if_given(cls, v: object) -> object:
        """YYYY-MM-DD stays a date; anything with a time stays a datetime (with its zone)."""
        if isinstance(v, str):
            return date.fromisoformat(v) if _ISO_DATE.fullmatch(v) else datetime.fromisoformat(v)
        return v


class SearchResult(BaseModel):
    """What a Searcher returns: the records and the run that documents how they were found."""

    run: SearchRun
    papers: list[Paper]


class DedupResult(BaseModel):
    """Deduplicated records, and which records were merged into each kept one
    (PRISMA reports the number of duplicates removed)."""

    papers: list[Paper]
    merged: dict[str, list[str]] = {}  # kept paper_id -> paper_ids merged into it

    @property
    def n_removed(self) -> int:
        return sum(len(ids) for ids in self.merged.values())


class Citation(BaseModel):
    """citing paper cites cited paper; context is where in the citing paper, if known."""

    citing_paper_id: str
    cited_paper_id: str
    context: EvidenceSpan | None = None
    provenance: Provenance


# --- Retrieval -----------------------------------------------------------------

ArtifactFormat = Literal["jats-xml", "pdf", "html", "table", "image", "text", "other"]


class Artifact(BaseModel):
    """One retrieved file: the main full text, a supplementary file, or a linked resource."""

    role: Literal["main", "supplement", "linked"]
    format: ArtifactFormat
    path: str
    sha256: str  # of the raw file; the main file's becomes the parser's input hash
    url: str | None = None
    label: str | None = None  # e.g. "Supplementary Table S2"


def _check_artifacts(status: str, artifacts: list[Artifact]) -> None:
    """A retrieved record has exactly one main file; any other status has no files."""
    if status == "retrieved":
        if sum(a.role == "main" for a in artifacts) != 1:
            raise ValueError("status 'retrieved' requires exactly one main artifact")
    elif artifacts:
        raise ValueError(f"status {status!r} must not list artifacts")


class RetrievalAttempt(BaseModel):
    """One source tried for one paper."""

    paper_id: str
    source: str  # e.g. "pmc-oa", "europepmc", "unpaywall"
    status: Literal["retrieved", "not_found", "error"]
    artifacts: list[Artifact] = []
    detail: str = ""  # why not found / error message
    provenance: Provenance

    @model_validator(mode="after")
    def _artifacts_match_status(self) -> RetrievalAttempt:
        _check_artifacts(self.status, self.artifacts)
        return self


class RetrievalResult(Extensible):
    """Final retrieval state of a paper (input to parsing and to the PRISMA flow).

    needs_upload: every automated source failed; a person must upload the file.
    not_retrieved: the paper could not be obtained at all.
    """

    paper_id: str
    status: Literal["retrieved", "needs_upload", "not_retrieved"]
    source: str | None = None  # e.g. "pmc-oa", "manual-upload"
    artifacts: list[Artifact] = []
    attempts: list[RetrievalAttempt] = []
    provenance: Provenance

    @model_validator(mode="after")
    def _artifacts_match_status(self) -> RetrievalResult:
        _check_artifacts(self.status, self.artifacts)
        if (self.status == "retrieved") != (self.source is not None):
            raise ValueError("source is set if and only if status is 'retrieved'")
        return self

    @property
    def main(self) -> Artifact | None:
        return next((a for a in self.artifacts if a.role == "main"), None)


# --- Annotation ------------------------------------------------------------------


class Entity(BaseModel):
    span: EvidenceSpan
    type: str  # e.g. "Gene", "Disease"; vocabulary depends on the annotator
    concept_id: str | None = None  # set when the annotator also links, e.g. PubTator3


class Annotations(BaseModel):
    document_id: str
    sentences: list[EvidenceSpan] = []
    entities: list[Entity] = []
    provenance: Provenance
