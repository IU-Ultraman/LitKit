"""Importers of searches a person ran in a database's own interface (`SearchImporter`),
shared by every pipeline. Stubs for now: each method raises NotImplementedError until it is
written."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from litkit.schemas import SearchResult


class RisImporter:
    """A search exported as RIS from a database's own interface (Embase, Web of Science, ...)."""

    format = "ris"

    def load(self, path: Path, source: str, query: str, run_at: date, run_id: str) -> SearchResult:
        raise NotImplementedError
