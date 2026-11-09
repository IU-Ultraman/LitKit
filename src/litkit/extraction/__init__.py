"""Module 3, information extraction: fill a study's extraction form and extract findings,
each value backed by evidence.

LLMs return quotes; spans are created with litkit.evidence.locate, never by the model.
Implementations take their LLM as an `litkit.llm.LLMClient` when constructed.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from litkit import evidence
from litkit.results import Failure, StepResult, WithLeads, json_safe, run_step
from litkit.schemas import (
    Annotations,
    Document,
    EvidenceAssertion,
    ExtractionField,
    ExtractionForm,
    ExtractionRecord,
)


class FormDesigner(Protocol):
    """Drafts an extraction form from the study's question and sample documents; a person
    edits and confirms it."""

    def draft(self, instructions: str, samples: list[Document]) -> ExtractionForm: ...


class FormExtractor(Protocol):
    strategy: str

    def extract(
        self, document: Document, form: ExtractionForm, annotations: Annotations | None
    ) -> list[ExtractionRecord] | WithLeads[list[ExtractionRecord]]:
        """One record per occurrence of each field the document reports, and a
        "not_reported" record for a field it does not report. A value without located
        evidence is not a record: leave it out (the step reports it) or send it to review."""
        ...


class AssertionExtractor(Protocol):
    strategy: str

    def extract(
        self, document: Document, annotations: Annotations | None
    ) -> list[EvidenceAssertion] | WithLeads[list[EvidenceAssertion]]: ...


class Verifier(Protocol):
    name: str  # e.g. "checks+verify-agent", "dual-extractor+judge"

    def verify(self, document: Document, assertions: list[EvidenceAssertion]) -> list[EvidenceAssertion]:
        """Set verification on each assertion (verified / rejected) and add omitted findings."""
        ...


# --- Validation --------------------------------------------------------------------


def _check_value(r: ExtractionRecord, f: ExtractionField) -> None:
    v = r.value
    ok = {
        "text": isinstance(v, str),
        "number": isinstance(v, int | float) and not isinstance(v, bool),
        "boolean": isinstance(v, bool),
        "category": isinstance(v, str) and (not f.categories or v in f.categories),
        "list": isinstance(v, list) and all(isinstance(x, str) for x in v)
        and (not f.categories or all(x in f.categories for x in v)),
    }[f.type]
    if not ok:
        allowed = f" from {f.categories}" if f.categories else ""
        raise ValueError(f"field {f.name!r} ({f.type}{allowed}) cannot hold {v!r}")


def check_record(r: ExtractionRecord, form: ExtractionForm, document: Document) -> None:
    """Raise ValueError unless the record fits a confirmed form and its document: known
    field, value of the field's type, a reported value backed by evidence that points into
    the document. Components (e.g. extractor A, B, judge) are checked the same way."""
    if form.status != "confirmed":
        raise ValueError(f"form {form.form_id} v{form.version} is not confirmed")
    if (r.form_id, r.form_version) != (form.form_id, form.version):
        raise ValueError(f"record is for form {r.form_id} v{r.form_version}, not {form.form_id} v{form.version}")
    if (r.paper_id, r.document_id) != (document.paper_id, document.document_id):
        raise ValueError(f"record is for {r.paper_id} / {r.document_id}, not {document.paper_id} / {document.document_id}")
    f = next((f for f in form.fields if f.name == r.field), None)
    if f is None:
        raise ValueError(f"field {r.field!r} is not in form {form.form_id}")
    if r.status == "reported":
        _check_value(r, f)
        if not r.evidence:
            raise ValueError(f"reported value of {r.field!r} has no evidence")
    for span in r.evidence:
        evidence.check(span, document)
    for part in r.components:
        check_record(part, form, document)


def check_records(records: list[ExtractionRecord], form: ExtractionForm, document: Document) -> None:
    """Raise ValueError unless one document's records fit the form as a set: unique
    record_ids, at most one record for a cardinality-"one" field, no two records of a
    "many" field with the same occurrence and value, and every required field present
    (reported or not_reported). Each record must also pass check_record."""
    ids = [r.record_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record_id")
    for r in records:
        check_record(r, form, document)
    by_field: dict[str, list[ExtractionRecord]] = defaultdict(list)
    for r in records:
        by_field[r.field].append(r)
    for f in form.fields:
        rs = by_field.get(f.name, [])
        if f.required and not rs:
            raise ValueError(f"required field {f.name!r} has no record")
        if f.cardinality == "one" and len(rs) > 1:
            raise ValueError(f"field {f.name!r} takes one record per document, got {len(rs)}")
        seen = set()
        for r in rs:
            key = (tuple(sorted(r.occurrence.items())), repr(r.value))
            if key in seen:
                raise ValueError(f"field {f.name!r} has two records with occurrence {r.occurrence} and value {r.value!r}")
            seen.add(key)


def check_assertion(a: EvidenceAssertion, document: Document) -> None:
    """Raise ValueError unless the assertion is about the document's paper and its evidence
    and mention spans point into the document."""
    if a.paper_id != document.paper_id:
        raise ValueError(f"assertion is for {a.paper_id}, not {document.paper_id}")
    for span in a.evidence:
        evidence.check(span, document)
    for m in (a.subject, a.object):
        if m.span is not None:
            evidence.check(m.span, document)


# --- Entry points --------------------------------------------------------------------


def extract(
    documents: list[Document],
    form: ExtractionForm,
    extractor: FormExtractor,
    *,
    run_id: str,
    annotations: dict[str, Annotations] | None = None,
) -> StepResult[ExtractionRecord]:
    """Fill the form for each document with an injected FormExtractor. Each record is
    checked (check_record); then each document's valid records as a set (check_records),
    also when the extractor returned none: if the set breaks the form (e.g. a required
    field has no record), that document's records all become one failure."""
    if form.status != "confirmed":
        raise ValueError(f"form {form.form_id} v{form.version} is not confirmed; confirm it before extracting")
    annotations = annotations or {}
    docs = {d.document_id: d for d in documents}
    result = run_step(
        "extract", run_id, documents,
        key=lambda d: d.document_id,
        call=lambda d: extractor.extract(d, form, annotations.get(d.document_id)),
        expect=ExtractionRecord, validate=lambda d, r: check_record(r, form, d), many=True,
    )
    by_doc: dict[str, list[ExtractionRecord]] = defaultdict(list)
    for r in result.outputs:
        by_doc[r.document_id].append(r)
    kept, failed = [], {f.item_id for f in result.failures}
    for doc_id, doc in docs.items():
        records = by_doc.get(doc_id, [])
        if not records and doc_id in failed:
            continue  # already a failure; nothing came back to check as a set
        try:
            check_records(records, form, doc)
            kept.extend(records)
        except ValueError as e:
            result.failures.append(Failure(item_id=doc_id, stage="validation", error_type="ValueError",
                                           message=str(e), output=json_safe(records)))
    result.outputs = kept
    return result


def extract_assertions(
    documents: list[Document],
    extractor: AssertionExtractor,
    *,
    run_id: str,
    annotations: dict[str, Annotations] | None = None,
) -> StepResult[EvidenceAssertion]:
    """Extract findings from each document with an injected AssertionExtractor; each
    assertion is checked with check_assertion."""
    annotations = annotations or {}
    return run_step(
        "extract_assertions", run_id, documents,
        key=lambda d: d.document_id,
        call=lambda d: extractor.extract(d, annotations.get(d.document_id)),
        expect=EvidenceAssertion, validate=lambda d, a: check_assertion(a, d), many=True,
    )
