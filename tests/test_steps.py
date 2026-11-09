"""Entry points: an injected implementation runs per item; outputs are validated; failures
are collected, never raised, unless the caller asks (raise_for_failures)."""
import json
from datetime import date

import pytest
from conftest import decision, prov

from litkit.classification import classify
from litkit.evidence import locate
from litkit.extraction import check_record, check_records, extract, extract_assertions
from litkit.normalization import check_grounding, normalize
from litkit.preparation.parsing import parse
from litkit.preparation.retrieval import retrieve
from litkit.preparation.search import search
from litkit.results import StepFailed, WithLeads
from litkit.schemas import (
    Artifact,
    ConceptMention,
    Document,
    EvidenceAssertion,
    ExtractionField,
    ExtractionForm,
    ExtractionRecord,
    Grounding,
    NormalizedConcept,
    Paper,
    Provenance,
    RetrievalResult,
    SearchLead,
    SearchResult,
    SearchRun,
)

RUN = "run-1"
P1 = Paper(paper_id="p1", title="Drug X trial", abstract="Hazard ratio 1.42 at 6 months and 1.18 at 12 months.")
P2 = Paper(paper_id="p2", title="Other", abstract="Nothing here.")


def doc_of(p: Paper) -> Document:
    return Document.from_abstract(p, Provenance(producer="search-record", run_id=RUN))


def lead(value: str, run_id: str = RUN) -> SearchLead:
    return SearchLead(kind="keyword", value=value, origin="classification", provenance=Provenance(producer="t", run_id=run_id))


# --- runner behaviour, via classify ---------------------------------------------------


def test_failures_are_collected_with_json_safe_output(screening_task):
    task = screening_task.model_copy(update={"input": "abstract", "reasons_required_for": []})

    class Mixed:
        strategy = "mixed"

        def classify(self, paper, document, task):
            if paper.paper_id == "p1":
                return WithLeads(decision(task, "include", paper_id="p1", document_id=None,
                                          provenance=prov(RUN)), [lead("drug x")])
            if paper.paper_id == "p2":
                return decision(task, "maybe", paper_id="p2", provenance=prov(RUN))  # not a label
            if paper.paper_id == "p3":
                raise RuntimeError("model timed out")
            return object()  # not a Classification, not JSON

    papers = [P1, P2, Paper(paper_id="p3", title="t"), Paper(paper_id="p4", title="t")]
    r = classify(papers, task, Mixed(), run_id=RUN)
    assert [c.paper_id for c in r.outputs] == ["p1"]
    assert [lead.value for lead in r.leads] == ["drug x"]
    f = {x.item_id: x for x in r.failures}
    assert (f["p2"].stage, f["p3"].stage, f["p4"].stage) == ("validation", "implementation", "validation")
    assert f["p2"].output["labels"] == ["maybe"]
    assert f["p4"].output["unserializable"] == "object"
    json.dumps([x.model_dump(mode="json") for x in r.failures])  # always serializable
    with pytest.raises(StepFailed, match="3 failure"):
        r.raise_for_failures()


def test_run_id_must_match_for_outputs_components_and_leads(screening_task):
    task = screening_task.model_copy(update={"input": "abstract"})
    other = prov("run-0")

    class Stale:
        strategy = "stale"

        def __init__(self, kind):
            self.kind = kind

        def classify(self, paper, document, task):
            if self.kind == "output":
                return decision(task, "include", paper_id=paper.paper_id, document_id=None, provenance=other)
            if self.kind == "component":
                part = decision(task, "include", paper_id=paper.paper_id, document_id=None, provenance=other)
                return decision(task, "include", paper_id=paper.paper_id, document_id=None,
                                provenance=prov(RUN), components=[part])
            return WithLeads(decision(task, "include", paper_id=paper.paper_id, document_id=None,
                                      provenance=prov(RUN)), [lead("x", "run-0")])

    for kind in ("output", "component", "lead"):
        r = classify([P1], task, Stale(kind), run_id=RUN)
        assert not r.outputs and "run_id" in r.failures[0].message, kind


def test_classify_checks_evidence_against_the_document_used(screening_task):
    task = screening_task.model_copy(update={"input": "abstract", "reasons_required_for": []})
    d1, d2 = doc_of(P1), doc_of(P2)
    span_in_d1 = locate("hazard ratio", d1)[0]

    class Cites:
        strategy = "cites"

        def classify(self, paper, document, task):
            return decision(task, "include", paper_id=paper.paper_id, document_id=document.document_id if document else None,
                            evidence=[span_in_d1], provenance=prov(RUN))

    r = classify([P1, P2, Paper(paper_id="p3", title="t")], task, Cites(), run_id=RUN,
                 documents={"p1": d1, "p2": d2})
    assert [c.paper_id for c in r.outputs] == ["p1"]
    msgs = {f.item_id: f.message for f in r.failures}
    assert "is in" in msgs["p2"] and "cannot cite evidence" in msgs["p3"]


# --- preparation ------------------------------------------------------------------------


def test_search_validates_the_run_record():
    class Fake:
        source = "pubmed"

        def __init__(self, n_results):
            self.n_results = n_results

        def search(self, query, max_results, date_from=None, date_to=None, filters=None):
            run = SearchRun(source="pubmed", query=query, date_to=date_to, run_at="2026-11-03",
                            n_results=self.n_results, paper_ids=["p1", "p2"], provenance=prov(RUN))
            return SearchResult(run=run, papers=[P1, P2])

    ok = search("drug x", Fake(100), 2, run_id=RUN, date_to=date(2026, 11, 2))
    assert len(ok.outputs) == 1 and not ok.failures
    bad = search("drug x", Fake(1), 2, run_id=RUN)
    assert "below" in bad.failures[0].message


def test_retrieve_and_parse(tmp_path):
    class Found:
        name = "pmc-oa"

        def retrieve(self, paper, out_dir):
            from litkit.schemas import RetrievalAttempt
            if paper.paper_id == "p2":
                return RetrievalAttempt(paper_id="p2", source=self.name, status="not_found", provenance=prov(RUN))
            main = Artifact(role="main", format="jats-xml", path="p1.xml", sha256="a" * 64)
            return RetrievalAttempt(paper_id="p1", source=self.name, status="retrieved", artifacts=[main], provenance=prov(RUN))

    got = retrieve([P1, P2], [Found()], tmp_path, run_id=RUN)
    assert [r.status for r in got.outputs] == ["retrieved", "needs_upload"] and not got.failures

    class Jats:
        name, version, formats = "jats", "1", {"jats-xml"}

        def __init__(self, sha):
            self.sha = sha

        def parse(self, result: RetrievalResult) -> Document:
            d = doc_of(P1)
            return d.model_copy(update={"kind": "fulltext", "parser": "jats", "parser_version": "1",
                                        "source_sha256": self.sha,
                                        "provenance": prov(RUN).model_copy(update={"input_hash": self.sha})})

    parsed = parse(got.outputs, Jats("a" * 64), run_id=RUN)
    assert [d.paper_id for d in parsed.outputs] == ["p1"]
    assert [(f.item_id, f.stage) for f in parsed.failures] == [("p2", "input")]
    wrong = parse(got.outputs, Jats("b" * 64), run_id=RUN)
    assert "main file" in wrong.failures[1].message


# --- extraction ---------------------------------------------------------------------------

FORM = ExtractionForm(form_id="f", version=1, status="confirmed", fields=[
    ExtractionField(name="design", description="", type="category", categories=["rct", "cohort"], required=True),
    ExtractionField(name="hazard_ratio", description="", type="number", cardinality="many"),
    ExtractionField(name="countries", description="", type="list"),
])


def rec(doc, rid, field, value, quote=None, occurrence=None, **kw):
    return ExtractionRecord(
        record_id=rid, paper_id=doc.paper_id, document_id=doc.document_id, form_id="f", form_version=1,
        field=field, value=value, status="reported" if value is not None else "not_reported",
        occurrence=occurrence or {}, evidence=locate(quote, doc) if quote else [], provenance=prov(RUN), **kw,
    )


def test_cardinality_many_takes_one_record_per_occurrence():
    d = doc_of(P1)
    records = [
        rec(d, "r1", "design", "rct", "Drug X trial"),
        rec(d, "r2", "hazard_ratio", 1.42, "1.42 at 6 months", {"timepoint": "6 months"}),
        rec(d, "r3", "hazard_ratio", 1.18, "1.18 at 12 months", {"timepoint": "12 months"}),
        rec(d, "r4", "countries", None),  # not reported: no evidence needed
    ]
    check_records(records, FORM, d)
    with pytest.raises(ValueError, match="takes one record"):
        check_records([*records, rec(d, "r5", "design", "cohort", "Drug X trial")], FORM, d)
    with pytest.raises(ValueError, match="two records with occurrence"):
        check_records([*records, rec(d, "r6", "hazard_ratio", 1.42, "1.42", {"timepoint": "6 months"})], FORM, d)
    with pytest.raises(ValueError, match="required field"):
        check_records(records[1:], FORM, d)


def test_value_and_status_rules():
    d = doc_of(P1)
    with pytest.raises(ValueError, match="exactly when not_reported"):
        ExtractionRecord(record_id="x", paper_id="p1", document_id=d.document_id, form_id="f", form_version=1,
                         field="design", value=None, status="reported", provenance=prov(RUN))
    for bad, match in ((rec(d, "a", "design", "rct"), "no evidence"),
                       (rec(d, "b", "design", "case report", "Drug X trial"), "cannot hold"),
                       (rec(d, "c", "hazard_ratio", "1.42", "1.42"), "cannot hold"),
                       (rec(d, "d", "dose", 5.0, "Drug X"), "not in form")):
        with pytest.raises(ValueError, match=match):
            check_record(bad, FORM, d)


def test_extract_step():
    d1, d2 = doc_of(P1), doc_of(P2)

    class Extractor:
        strategy = "fake"

        def extract(self, document, form, annotations):
            if document.paper_id == "p1":
                return [rec(document, "r1", "design", "rct", "Drug X trial"),
                        rec(document, "r2", "hazard_ratio", 1.42, "1.42 at 6 months")]
            return [rec(document, "r4", "countries", None)]  # p2 misses required "design"

    r = extract([d1, d2], FORM, Extractor(), run_id=RUN)
    assert [x.record_id for x in r.outputs] == ["r1", "r2"]
    assert [(f.item_id, "required" in f.message) for f in r.failures] == [(d2.document_id, True)]
    with pytest.raises(ValueError, match="not confirmed"):
        extract([d1], FORM.model_copy(update={"status": "draft"}), Extractor(), run_id=RUN)


def test_extract_assertions_step():
    d = doc_of(P1)

    class Finds:
        strategy = "fake"

        def extract(self, document, annotations):
            m = ConceptMention(mention_id="m1", text="Drug X", span=locate("drug x", document)[0])
            bad = ConceptMention(mention_id="m2", text="Nothing", span=locate("nothing", doc_of(P2))[0])
            ev = locate("hazard ratio 1.42", document)
            return [EvidenceAssertion(assertion_id="a1", paper_id="p1", subject=m, predicate="affects",
                                      object=m, evidence=ev, provenance=prov(RUN)),
                    EvidenceAssertion(assertion_id="a2", paper_id="p1", subject=bad, predicate="affects",
                                      object=m, evidence=ev, provenance=prov(RUN))]

    r = extract_assertions([d], Finds(), run_id=RUN)
    assert [a.assertion_id for a in r.outputs] == ["a1"] and len(r.failures) == 1


# --- normalization ------------------------------------------------------------------------


def test_normalize_step_and_grounding_rules():
    mondo = NormalizedConcept(vocabulary="MONDO", concept_id="MONDO:0004975", concept_name="Alzheimer disease")
    hp = NormalizedConcept(vocabulary="HP", concept_id="HP:0000726", concept_name="Dementia")

    class Norm:
        vocabularies = frozenset({"MONDO"})

        def normalize(self, mention, document):
            g = Grounding(grounding_id=f"g-{mention.mention_id}", paper_id="p1", mention_id=mention.mention_id,
                          candidates=[mondo],
                          selected=mondo, provenance=prov(RUN))
            if mention.mention_id == "m2":
                return g.model_copy(update={"selected": hp})  # not a candidate
            if mention.mention_id == "m3":
                return g.model_copy(update={"candidates": [mondo, hp], "selected": None})  # HP not declared
            return WithLeads(g, [SearchLead(kind="synonym", value="AD", related_to="MONDO:0004975",
                                            origin="normalization", provenance=prov(RUN))])

    mentions = [ConceptMention(mention_id=m, text="Alzheimer's") for m in ("m1", "m2", "m3")]
    r = normalize(mentions, Norm(), run_id=RUN)
    assert [g.mention_id for g in r.outputs] == ["m1"] and r.leads[0].kind == "synonym"
    msgs = {f.item_id: f.message for f in r.failures}
    assert "not among the candidates" in msgs["m2"] and "outside" in msgs["m3"]
    # a reviewer's own concept is added as a candidate with source "human", then selected
    human = hp.model_copy(update={"source": "human"})
    g = r.outputs[0].model_copy(update={"candidates": [mondo, human], "selected": human})
    check_grounding(g, mentions[0])


# --- what each step checks about its implementation's output ------------------------------


def test_extract_checks_a_document_that_got_no_records():
    form = ExtractionForm(form_id="f", version=1, status="confirmed",
                          fields=[ExtractionField(name="n", description="sample size", type="number", required=True)])

    class Nothing:
        strategy = "nothing"

        def extract(self, document, form, annotations):
            return []

    res = extract([doc_of(P1)], form, Nothing(), run_id=RUN)
    assert res.outputs == [] and "required field 'n' has no record" in res.failures[0].message


def test_retrieve_rejects_an_attempt_for_another_paper(tmp_path):
    class Wrong:
        name = "pmc-oa"

        def retrieve(self, paper, out_dir):
            from litkit.schemas import RetrievalAttempt
            main = Artifact(role="main", format="jats-xml", path="p2.xml", sha256="a" * 64)
            return RetrievalAttempt(paper_id="p2", source=self.name, status="retrieved", artifacts=[main],
                                    provenance=prov(RUN))

    [r] = retrieve([P1], [Wrong()], tmp_path, run_id=RUN).outputs
    assert r.status == "needs_upload" and r.attempts[0].status == "error" and "p2" in r.attempts[0].detail


def test_parse_checks_parser_name_version_and_input_hash():
    main = Artifact(role="main", format="jats-xml", path="p1.xml", sha256="a" * 64)
    retrieved = RetrievalResult(paper_id="p1", status="retrieved", source="pmc-oa", artifacts=[main],
                                provenance=prov(RUN))

    class Jats:
        name, version, formats = "jats", "2", {"jats-xml"}

        def __init__(self, **update):
            self.update = update

        def parse(self, result):
            ok = {"kind": "fulltext", "parser": "jats", "parser_version": "2", "source_sha256": "a" * 64,
                  "provenance": prov(RUN).model_copy(update={"input_hash": "a" * 64})}
            return doc_of(P1).model_copy(update=ok | self.update)

    assert len(parse([retrieved], Jats(), run_id=RUN).outputs) == 1
    assert "not jats 2" in parse([retrieved], Jats(parser_version="1"), run_id=RUN).failures[0].message
    assert "input_hash" in parse([retrieved], Jats(provenance=prov(RUN)), run_id=RUN).failures[0].message


def test_classify_rejects_a_document_of_the_wrong_kind(screening_task):
    task = screening_task.model_copy(update={"input": "abstract", "reasons_required_for": []})
    fulltext = doc_of(P1).model_copy(update={"kind": "fulltext", "parser_version": "1"})

    class Never:
        strategy = "never"

        def classify(self, paper, document, task):
            raise AssertionError("must not be called")

    res = classify([P1], task, Never(), run_id=RUN, documents={"p1": fulltext})
    assert [(f.item_id, f.stage, f.error_type) for f in res.failures] == [("p1", "input", "WrongDocumentKind")]


def test_search_run_must_record_its_source_and_filters():
    class Fake:
        source = "pubmed"

        def __init__(self, source, filters):
            self.run_source, self.run_filters = source, filters

        def search(self, query, max_results, date_from=None, date_to=None, filters=None):
            run = SearchRun(source=self.run_source, query=query, run_at=date(2026, 1, 1), n_results=0,
                            paper_ids=[], filters=self.run_filters, provenance=prov(RUN))
            return SearchResult(run=run, papers=[])

    assert not search("q", Fake("pubmed", {"lang": "en"}), 5, run_id=RUN, filters={"lang": "en"}).failures
    assert search("q", Fake("embase", {}), 5, run_id=RUN).failures
    assert search("q", Fake("pubmed", {}), 5, run_id=RUN, filters={"lang": "en"}).failures
