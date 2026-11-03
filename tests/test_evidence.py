import pytest

from litkit.evidence import check, locate
from litkit.schemas import Document, Paper, Paragraph, Provenance, Section, Sentence


def _doc(*paragraphs: list[str]) -> Document:
    """One section; each paragraph is a list of sentences joined by a space."""
    text, paras = "", []
    for i, sentences in enumerate(paragraphs):
        if text:
            text += "\n\n"
        p_start, sents = len(text), []
        for j, s in enumerate(sentences):
            if j:
                text += " "
            sents.append(Sentence(id=f"p{i}.k{j}", start=len(text), end=len(text) + len(s)))
            text += s
        paras.append(Paragraph(id=f"p{i}", start=p_start, end=len(text), sentences=sents))
    return Document(
        document_id="d1",
        paper_id="p",
        kind="fulltext",
        text=text,
        sections=[Section(id="s1", paragraphs=paras)],
        parser="test",
        parser_version="1",
        provenance=Provenance(producer="test", run_id="r1"),
    )


def test_locate_returns_exact_text_and_sentences():
    doc = _doc(["Patients were\nrandomized to   two arms.", "Outcomes improved."])
    [span] = locate("patients were randomized", doc)
    assert span.text == "Patients were\nrandomized"
    assert doc.text[span.start : span.end] == span.text
    assert span.sentence_ids == ["p0.k0"]
    [both] = locate("two arms. outcomes", doc)
    assert both.sentence_ids == ["p0.k0", "p0.k1"]
    check(both, doc)


def test_locate_handles_pdf_ligatures():
    [span] = locate("benefit", _doc(["No clear beneﬁt was seen."]))
    assert span.text == "beneﬁt"


def test_locate_returns_all_candidates_never_across_paragraphs():
    doc = _doc(["Risk increased."], ["Risk increased in women."])
    assert [s.sentence_ids for s in locate("risk increased", doc)] == [["p0.k0"], ["p1.k0"]]
    assert locate("increased. risk", doc) == []  # would span two paragraphs
    assert locate("risk decreased", doc) == []
    assert locate("   ", doc) == []


def test_within_restricts_to_cited_sentences():
    doc = _doc(["Risk increased.", "Risk increased again.", "Risk increased once more."])
    assert [s.sentence_ids for s in locate("risk increased", doc, within=["p0.k1"])] == [["p0.k1"]]
    # consecutive cited sentences are one region, so a quote may run across them
    assert len(locate("increased. risk increased again", doc, within=["p0.k0", "p0.k1"])) == 1
    with pytest.raises(ValueError, match="no sentence or paragraph"):
        locate("risk", doc, within=["nope"])


def test_check_rejects_wrong_sentence_ids_or_text():
    doc = _doc(["Risk increased.", "Then fell."])
    [span] = locate("then fell", doc)
    with pytest.raises(ValueError, match="sentence_ids"):
        check(span.model_copy(update={"sentence_ids": ["p0.k0"]}), doc)
    with pytest.raises(ValueError, match="does not match"):
        check(span.model_copy(update={"start": 0, "end": 9, "text": "Then fell"}), doc)


def test_abstract_document_and_document_rules():
    doc = Document.from_abstract(Paper(paper_id="x", title="T", abstract="A b."), Provenance(producer="t", run_id="r"))
    assert doc.text == "T\n\nA b."
    assert [p.id for _, p in doc.paragraphs()] == ["title.p1", "abstract.p1"]
    assert locate("a b", doc)[0].sentence_ids == []  # not segmented
    with pytest.raises(ValueError, match="outside paragraph"):
        Document(document_id="d", paper_id="p", kind="abstract", text="abc", parser="t",
                 sections=[Section(id="s", paragraphs=[Paragraph(id="p1", start=0, end=2,
                                                                  sentences=[Sentence(id="k", start=0, end=3)])])],
                 provenance=Provenance(producer="t", run_id="r"))


def test_citation_marker_must_lie_inside_its_sentence():
    from litkit.schemas import CitationMarker, Reference

    doc = _doc(["Risk rose [1].", "It fell [2]."])
    ok = CitationMarker(marker="[1]", start=10, end=13, ref_ids=["r1"], sentence_id="p0.k0")
    refs = [Reference(ref_id="r1"), Reference(ref_id="r2")]
    doc.model_validate({**doc.model_dump(), "citations": [ok.model_dump()], "references": [r.model_dump() for r in refs]})
    wrong = ok.model_copy(update={"sentence_id": "p0.k1"})  # offsets in sentence k0, named k1
    with pytest.raises(ValueError, match="not inside its sentence"):
        doc.model_validate({**doc.model_dump(), "citations": [wrong.model_dump()], "references": [r.model_dump() for r in refs]})
