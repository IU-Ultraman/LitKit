"""Retrieval: obtain the full text and supplementary files of a paper within license terms.

Default retrievers use open-access sources only (e.g. PMC OA, Europe PMC, Unpaywall).
Sources that need institutional access (e.g. an ezproxy session) are separate Retrievers
that a pipeline enables explicitly. Papers no retriever can get become `needs_upload`
and a person uploads them.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

from litkit.results import StepResult, run_step
from litkit.schemas import Artifact, Paper, Provenance, RetrievalAttempt, RetrievalResult

_FORMATS = {".xml": "jats-xml", ".pdf": "pdf", ".html": "html", ".htm": "html"}


class Retriever(Protocol):
    name: str  # = RetrievalAttempt.source

    def retrieve(self, paper: Paper, out_dir: Path) -> RetrievalAttempt:
        """One source only: "retrieved" with the main file (and any supplements), or "not_found"."""
        ...


def retrieve_with_fallbacks(
    paper: Paper, retrievers: list[Retriever], out_dir: Path, run_id: str
) -> RetrievalResult:
    """Try the sources in order and keep every attempt. Only when all of them fail
    does the paper become needs_upload. An attempt for another paper or naming another
    source is recorded as an error of that retriever; its files are not used."""
    attempts: list[RetrievalAttempt] = []
    for r in retrievers:
        try:
            attempt = r.retrieve(paper, out_dir)
            if (attempt.paper_id, attempt.source) != (paper.paper_id, r.name):
                raise ValueError(f"{r.name} returned an attempt for {attempt.paper_id} from {attempt.source!r}")
        except Exception as e:  # noqa: BLE001 -- one broken source must not stop the others
            attempt = RetrievalAttempt(
                paper_id=paper.paper_id,
                source=r.name,
                status="error",
                detail=repr(e),
                provenance=Provenance(producer=r.name, run_id=run_id),
            )
        attempts.append(attempt)
        if attempt.status == "retrieved":
            return RetrievalResult(
                paper_id=paper.paper_id,
                status="retrieved",
                source=attempt.source,
                artifacts=attempt.artifacts,
                attempts=attempts,
                provenance=Provenance(producer="retrieval", run_id=run_id),
            )
    return RetrievalResult(
        paper_id=paper.paper_id,
        status="needs_upload",
        attempts=attempts,
        provenance=Provenance(producer="retrieval", run_id=run_id),
    )


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mark_not_retrieved(result: RetrievalResult, run_id: str) -> RetrievalResult:
    """Terminal PRISMA state: a needs_upload paper nobody could obtain. Keeps the attempts."""
    if result.status != "needs_upload":
        raise ValueError(f"only needs_upload papers can be marked not_retrieved, got {result.status}")
    return result.model_copy(
        update={
            "status": "not_retrieved",
            "provenance": Provenance(producer="retrieval.mark_not_retrieved", run_id=run_id),
        }
    )


def register_upload(
    paper_id: str,
    path: Path,
    run_id: str,
    attempts: list[RetrievalAttempt] = (),
    supplements: list[Artifact] = (),
) -> RetrievalResult:
    """Record a manually uploaded full text (e.g. a PDF a reviewer downloaded).
    Pass the earlier automated attempts to keep the full retrieval history."""
    main = Artifact(
        role="main", format=_FORMATS[path.suffix.lower()], path=str(path), sha256=file_sha256(path)
    )
    return RetrievalResult(
        paper_id=paper_id,
        status="retrieved",
        source="manual-upload",
        artifacts=[main, *supplements],
        attempts=list(attempts),
        provenance=Provenance(producer="manual-upload", run_id=run_id),
    )


def retrieve(papers: list[Paper], retrievers: list[Retriever], out_dir: Path, *, run_id: str) -> StepResult[RetrievalResult]:
    """retrieve_with_fallbacks for each paper. needs_upload is a normal output, not a
    failure: whether and when a person uploads the file is the pipeline's decision."""

    def validate(paper: Paper, r: RetrievalResult) -> None:
        if r.paper_id != paper.paper_id:
            raise ValueError(f"result is for {r.paper_id}, not {paper.paper_id}")

    return run_step(
        "retrieve", run_id, papers,
        key=lambda p: p.paper_id,
        call=lambda p: retrieve_with_fallbacks(p, retrievers, out_dir, run_id),
        expect=RetrievalResult, validate=validate,
    )


# --- Shared implementations (stubs: raise NotImplementedError until written) ---------------


class EuropePMCRetriever:
    """Open-access JATS XML from Europe PMC by PMCID (looked up from PMID / DOI when missing)."""

    name = "europepmc"

    def retrieve(self, paper: Paper, out_dir: Path) -> RetrievalAttempt:
        raise NotImplementedError
