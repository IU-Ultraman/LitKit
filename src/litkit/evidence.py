"""Locate LLM-cited quotes in a document. EvidenceSpans are only ever created here.

Policy for callers: 0 spans = unsupported quote; 1 span = use it; several spans =
ambiguous, never pick the first. Ask for a longer quote, disambiguate with context
(e.g. `within` the sentences the model cited), or send to human review.
"""
from __future__ import annotations

import unicodedata

from litkit.schemas import Document, EvidenceSpan


def _normalize(text: str) -> tuple[str, list[int]]:
    """Casefold, NFKC (e.g. PDF ligatures) and collapse whitespace; map each output
    character back to its index in the original text."""
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                index.append(i)
            continue
        for c in unicodedata.normalize("NFKC", ch).casefold():
            out.append(c)
            index.append(i)
    return "".join(out), index


def _regions(document: Document, within: list[str] | None) -> list[tuple[int, int]]:
    """Text ranges a quote may lie in. Without `within`: each paragraph (a quote never
    spans two paragraphs). With `within` (sentence and/or paragraph ids): those ranges,
    with consecutive listed sentences of one paragraph joined, so a quote may run across
    them."""
    if within is None:
        return [(p.start, p.end) for _, p in document.paragraphs()]
    wanted = set(within)
    found: set[str] = set()
    regions: list[tuple[int, int]] = []
    for _, p in document.paragraphs():
        if p.id in wanted:
            found.add(p.id)
            regions.append((p.start, p.end))
            continue
        run: tuple[int, int] | None = None
        for t in p.sentences:
            if t.id in wanted:
                found.add(t.id)
                run = (run[0], t.end) if run else (t.start, t.end)
            elif run:
                regions.append(run)
                run = None
        if run:
            regions.append(run)
    if missing := wanted - found:
        raise ValueError(f"no sentence or paragraph {sorted(missing)} in {document.document_id}")
    return regions


def locate(quote: str, document: Document, within: list[str] | None = None) -> list[EvidenceSpan]:
    """Every place the quote occurs, ignoring case, whitespace and Unicode compatibility
    differences, in document order. Span text is cut from the original text and
    sentence_ids are filled from the document's segmentation."""
    q, _ = _normalize(quote)
    q = q.strip()
    if not q:
        return []
    spans = []
    for lo, hi in _regions(document, within):
        norm, index = _normalize(document.text[lo:hi])
        pos = norm.find(q)
        while pos != -1:
            start, end = lo + index[pos], lo + index[pos + len(q) - 1] + 1
            spans.append(
                EvidenceSpan(
                    document_id=document.document_id,
                    start=start,
                    end=end,
                    text=document.text[start:end],
                    sentence_ids=document.sentence_ids_for(start, end),
                )
            )
            pos = norm.find(q, pos + 1)
    return sorted(spans, key=lambda s: s.start)


def check(span: EvidenceSpan, document: Document) -> None:
    """Raise ValueError unless the span belongs to the document, its text is the exact
    slice, and its sentence_ids are the sentences it overlaps."""
    if span.document_id != document.document_id:
        raise ValueError(f"span is in {span.document_id}, not {document.document_id}")
    if span.end > len(document.text) or document.text[span.start : span.end] != span.text:
        raise ValueError(f"span {span.start}-{span.end} does not match the document text")
    if span.sentence_ids != (expected := document.sentence_ids_for(span.start, span.end)):
        raise ValueError(f"span {span.start}-{span.end} has sentence_ids {span.sentence_ids}, expected {expected}")
