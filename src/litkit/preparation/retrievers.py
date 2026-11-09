"""Full-text retrievers (`Retriever`), shared by every pipeline: one source each; `retrieve`
tries them in order. Stubs for now: each method raises NotImplementedError until it is
written."""
from __future__ import annotations

from pathlib import Path

from litkit.schemas import Paper, RetrievalAttempt


class EuropePMCRetriever:
    """Open-access JATS XML from Europe PMC by PMCID (looked up from PMID / DOI when missing)."""

    name = "europepmc"

    def retrieve(self, paper: Paper, out_dir: Path) -> RetrievalAttempt:
        raise NotImplementedError
