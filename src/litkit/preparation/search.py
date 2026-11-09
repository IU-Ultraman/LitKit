"""Search: query generation, database search, import of manual searches, deduplication,
and reference-based expansion (snowballing).

Search expansion is not only done here: classification, extraction and human review
also propose SearchLeads. A pipeline collects them, has a person accept or reject them,
and feeds accepted keyword leads to a QueryGenerator and accepted reference leads to
screening as new candidate papers.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Protocol

from litkit.results import StepResult, check_run_id, run_step
from litkit.schemas import Citation, DedupResult, Paper, Provenance, SearchLead, SearchResult


class Searcher(Protocol):
    source: str  # e.g. "pubmed", "europepmc", "arxiv"

    def search(
        self,
        query: str,
        max_results: int,
        date_from: date | None = None,
        date_to: date | None = None,
        filters: dict[str, str] | None = None,
    ) -> SearchResult:
        """The records found and the SearchRun that documents the query (for PRISMA)."""
        ...


class SearchImporter(Protocol):
    """Loads a search a person ran in a database's own interface (e.g. Embase, Web of
    Science) from its export file."""

    format: str  # e.g. "ris", "nbib", "csv"

    def load(self, path: Path, source: str, query: str, run_at: date, run_id: str) -> SearchResult: ...


class QueryGenerator(Protocol):
    def generate(self, research_question: str, source: str, leads: list[SearchLead]) -> str:
        """A query in the syntax of `source`. leads: accepted keyword leads to add."""
        ...


class ReferenceSource(Protocol):
    def references(self, paper: Paper) -> list[tuple[Citation, Paper]]:
        """Papers cited by this paper, each with the citation edge (e.g. via PubMed or Crossref)."""
        ...


def deduplicate(papers: list[Paper]) -> DedupResult:
    """Merge records of the same paper found in several sources (DOI, PMID, then title).
    The kept record combines the identifiers and fields of the merged ones."""
    raise NotImplementedError


def snowball(
    included: list[Paper], refs: ReferenceSource, run_id: str
) -> tuple[list[Citation], list[SearchLead]]:
    """Citation edges of the included papers, and one reference lead per cited paper.
    Screening the cited papers is the pipeline's next step, with the same task as the
    main search."""
    citations, leads = [], []
    for paper in included:
        for citation, cited in refs.references(paper):
            citations.append(citation)
            leads.append(
                SearchLead(
                    kind="reference",
                    value=cited.doi or cited.pmid or cited.paper_id,
                    paper=cited,
                    found_in=paper.paper_id,
                    origin="snowball",
                    provenance=Provenance(producer="snowball", run_id=run_id),
                )
            )
    return citations, leads


def check_search_result(r: SearchResult) -> None:
    """Raise ValueError unless the papers are exactly the run's records (no duplicates)
    and the reported hit count is not below the number retrieved."""
    ids = [p.paper_id for p in r.papers]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate paper_id in search results")
    if set(ids) != set(r.run.paper_ids) or len(r.run.paper_ids) != len(set(r.run.paper_ids)):
        raise ValueError("papers and SearchRun.paper_ids differ")
    if r.run.n_results < len(ids):
        raise ValueError(f"n_results {r.run.n_results} is below the {len(ids)} records retrieved")


def search(
    query: str,
    searcher: Searcher,
    max_results: int,
    *,
    run_id: str,
    date_from: date | None = None,
    date_to: date | None = None,
    filters: dict[str, str] | None = None,
) -> StepResult[SearchResult]:
    """Run one query with an injected Searcher (PubMed, Europe PMC, ...). The SearchRun
    must record this searcher's source, the query, its limits, filters and run_id."""

    def validate(_: str, r: SearchResult) -> None:
        check_run_id(r.run, run_id)
        if (r.run.source, r.run.query, r.run.date_from, r.run.date_to, r.run.filters) != (
                searcher.source, query, date_from, date_to, filters or {}):
            raise ValueError("SearchRun does not record the source, query, date limits and filters it was run with")
        check_search_result(r)

    return run_step(
        "search", run_id, [query],
        key=lambda q: f"{searcher.source}:{q}",
        call=lambda q: searcher.search(q, max_results, date_from=date_from, date_to=date_to, filters=filters),
        expect=SearchResult, validate=validate,
    )


# --- Shared implementations (stubs: raise NotImplementedError until written) ---------------


class PubMedSearcher:
    """NCBI E-utilities: esearch for the hit count and PMIDs, efetch for the records."""

    source = "pubmed"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key

    def search(self, query: str, max_results: int, date_from: date | None = None, date_to: date | None = None,
               filters: dict[str, str] | None = None) -> SearchResult:
        raise NotImplementedError


class EuropePMCSearcher:
    """Europe PMC REST search with cursor paging."""

    source = "europepmc"

    def search(self, query: str, max_results: int, date_from: date | None = None, date_to: date | None = None,
               filters: dict[str, str] | None = None) -> SearchResult:
        raise NotImplementedError


class ArxivSearcher:
    """arXiv API (Atom feed)."""

    source = "arxiv"

    def search(self, query: str, max_results: int, date_from: date | None = None, date_to: date | None = None,
               filters: dict[str, str] | None = None) -> SearchResult:
        raise NotImplementedError


class RisImporter:
    """A search exported as RIS from a database's own interface (Embase, Web of Science, ...)."""

    format = "ris"

    def load(self, path: Path, source: str, query: str, run_at: date, run_id: str) -> SearchResult:
        raise NotImplementedError
