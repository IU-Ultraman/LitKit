"""Parsers (`Parser`), shared by every pipeline: a retrieved main file -> a fulltext
`Document` with sections, paragraphs, sentences, citations and references. Stubs for now:
each method raises NotImplementedError until it is written."""
from __future__ import annotations

from litkit.schemas import Document, RetrievalResult


class JatsParser:
    """JATS XML (Europe PMC / PMC)."""

    name = "jats"
    version = "0.1.0"

    def __init__(self):
        self.formats = {"jats-xml"}  # Parser.formats: set of main-file formats

    def parse(self, result: RetrievalResult) -> Document:
        raise NotImplementedError


class PdfParser:
    """PDF text (no layout): for manual uploads."""

    name = "pdf"
    version = "0.1.0"

    def __init__(self):
        self.formats = {"pdf"}  # Parser.formats: set of main-file formats

    def parse(self, result: RetrievalResult) -> Document:
        raise NotImplementedError
