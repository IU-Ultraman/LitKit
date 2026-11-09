"""Parsing: turn retrieved files into a Document. No network access."""
from __future__ import annotations

from typing import Protocol

from litkit.results import Failure, StepResult, run_step
from litkit.schemas import ArtifactFormat, Document, RetrievalResult


class Parser(Protocol):
    name: str  # e.g. "jats", "grobid"
    version: str  # stored on the Document; a new version yields a new document_id
    formats: set[ArtifactFormat]  # main-file formats this parser accepts

    def parse(self, result: RetrievalResult) -> Document:
        """Parse the main file, and the supplementary files the parser supports, into one
        Document: one canonical text with sections, paragraphs (table rows and captions
        as paragraphs sharing a table_id), citation markers and references. Sentences may
        be left empty for a Segmenter. Sections from a supplement record its
        artifact_sha256. Record the main file's sha256 as source_sha256 and as
        provenance.input_hash."""
        ...


def check_parse(doc: Document, result: RetrievalResult, parser: Parser | None = None) -> None:
    """Raise ValueError unless the Document is a full text of the retrieved paper, parsed
    from its main file (source_sha256 and provenance.input_hash = the main file's sha256)
    and, when the parser is given, records that parser's name and version. Structure,
    offsets and citations are checked by Document itself."""
    if doc.paper_id != result.paper_id:
        raise ValueError(f"document is for {doc.paper_id}, not {result.paper_id}")
    if doc.kind != "fulltext":
        raise ValueError("a parsed artifact must give a fulltext Document")
    main = result.main
    if main is None or doc.source_sha256 != main.sha256:
        raise ValueError(f"source_sha256 {doc.source_sha256} is not the main file's {main.sha256 if main else None}")
    if doc.provenance.input_hash != main.sha256:
        raise ValueError(f"provenance.input_hash {doc.provenance.input_hash} is not the main file's {main.sha256}")
    if parser is not None and (doc.parser, doc.parser_version) != (parser.name, parser.version):
        raise ValueError(f"document says parser {doc.parser} {doc.parser_version}, "
                         f"not {parser.name} {parser.version}")


def parse(results: list[RetrievalResult], parser: Parser, *, run_id: str) -> StepResult[Document]:
    """Parse each retrieved paper whose main file the parser accepts; any other result
    (not retrieved, other format) becomes an "input" failure, so nothing is silently dropped."""
    takes = [r for r in results if r.status == "retrieved" and r.main and r.main.format in parser.formats]
    out = run_step("parse", run_id, takes, key=lambda r: r.paper_id, call=parser.parse, expect=Document,
                   validate=lambda r, d: check_parse(d, r, parser))
    skipped = [r for r in results if r not in takes]
    out.failures[:0] = [
        Failure(item_id=r.paper_id, stage="input", error_type="NotParseable",
                message=f"status {r.status}" if r.status != "retrieved"
                else f"main file format {r.main.format if r.main else None} not in {sorted(parser.formats)}")
        for r in skipped
    ]
    return out


# --- Shared implementations (stubs: raise NotImplementedError until written) ---------------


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
