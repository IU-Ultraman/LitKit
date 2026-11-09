"""Searchers (`Searcher`), shared by every pipeline. Stubs for now: each method raises
NotImplementedError until it is written."""
from __future__ import annotations

from datetime import date

from litkit.schemas import SearchResult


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
