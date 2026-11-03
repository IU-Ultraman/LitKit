"""Review of extraction records, assertions and groundings: review items, judgments
(accept / correct / reject / abstain), and finalize -> FinalResult | None."""
import json

import pytest
from conftest import decision, prov

from litkit.compare import exact_compare, normalized_compare, tolerant_compare
from litkit.normalization import check_grounding
from litkit.review import create_review_items, finalize
from litkit.schemas import (
    ConceptMention,
    EvidenceAssertion,
    EvidenceSpan,
    ExtractionRecord,
    Grounding,
    HumanJudgment,
    NormalizedConcept,
)

SPAN = EvidenceSpan(document_id="d1", start=0, end=4, text="1.42")
MONDO = NormalizedConcept(vocabulary="MONDO", concept_id="MONDO:0004975", concept_name="Alzheimer disease")


def record(value=1.42, confidence=0.9, rid="r1"):
    return ExtractionRecord(record_id=rid, paper_id="p1", document_id="d1", form_id="f", form_version=1,
                            field="hazard_ratio", value=value, evidence=[SPAN], confidence=confidence, provenance=prov())


def assertion(confidence=0.9):
    return EvidenceAssertion(assertion_id="a1", paper_id="p1", subject=ConceptMention(mention_id="s", text="APOE4"),
                             predicate="associated_with", object=ConceptMention(mention_id="o", text="AD"),
                             evidence=[SPAN], confidence=confidence, provenance=prov())


def grounding(selected=MONDO):
    return Grounding(grounding_id="g1", paper_id="p1", document_id="d1", mention_id="m1",
                     candidates=[MONDO], selected=selected, provenance=prov())


def judge(output, reviewer, action, value=None, kind=None, key=None, target=True):
    kind = kind or {"ExtractionRecord": "extraction", "EvidenceAssertion": "assertion", "Grounding": "grounding"}[
        type(output).__name__]
    key = key or {"extraction": "hazard_ratio", "assertion": "a1", "grounding": "m1"}[kind]
    tid = {"extraction": "r1", "assertion": "a1", "grounding": "g1"}[kind] if target else None
    return HumanJudgment(reviewer=reviewer, purpose="correction", subject_kind=kind, paper_id="p1",
                         subject_key=key, target_id=tid, action=action, value=value, saw_model_output=target)


# --- review items --------------------------------------------------------------------


def test_review_items_for_every_output_kind(screening_task):
    outputs = [
        record(confidence=0.95), record(confidence=0.5, rid="r2"), record(confidence=None, rid="r3"),
        assertion(confidence=0.4),
        grounding(), grounding(selected=None).model_copy(update={"grounding_id": "g2", "mention_id": "m2"}),
        decision(screening_task, "unsure", paper_id="p9", confidence=0.9),
    ]
    items = create_review_items(outputs, screening_task, threshold=0.8)
    assert [(i.subject_kind, i.target_id, i.reason) for i in items] == [
        ("extraction", "r2", ["low_confidence"]),
        ("extraction", "r3", ["no_confidence"]),
        ("assertion", "a1", ["low_confidence"]),
        ("grounding", "g2", ["unresolved"]),  # a resolved grounding is not queued: groundings have no confidence
        ("classification", outputs[-1].decision_id, ["abstain"]),
    ]
    assert items[0].document_id == "d1" and items[3].subject_key == "m2"
    with pytest.raises(ValueError, match="threshold"):
        create_review_items([record()])
    with pytest.raises(ValueError, match="need the task"):
        create_review_items([outputs[-1]], threshold=0.8)


# --- finalize: precedence and pending -----------------------------------------------


def test_without_judgments_the_model_stands_unless_review_is_required():
    f = finalize(record(), [], review_required=False, run_id="r")
    assert (f.result, f.basis, f.value, f.judgments) == ("accepted", "model", 1.42, [])
    assert finalize(record(), [], review_required=True, run_id="r") is None  # queued, not answered yet


def test_consensus_needs_two_different_reviewers():
    r = record()
    assert finalize(r, [judge(r, "R1", "accept")], review_required=True, run_id="r") is None
    f = finalize(r, [judge(r, "R1", "accept"), judge(r, "R2", "accept")], review_required=True, run_id="r")
    assert (f.result, f.basis) == ("accepted", "reviewer_consensus")
    with pytest.raises(ValueError, match="judged twice"):
        finalize(r, [judge(r, "R1", "accept"), judge(r, "R1", "reject")], review_required=True, run_id="r")
    # a single-reviewer workflow passes the reviewer as the adjudication
    f = finalize(r, [], adjudication=judge(r, "R1", "reject"), review_required=True, run_id="r")
    assert (f.result, f.basis, f.value) == ("rejected", "adjudicator", None)


def test_abstain_escalates_and_never_rejects():
    r = record()
    reviewers = [judge(r, "R1", "abstain"), judge(r, "R2", "reject")]
    assert finalize(r, reviewers, review_required=True, run_id="r") is None
    assert finalize(r, reviewers, adjudication=judge(r, "R3", "abstain"), review_required=True, run_id="r") is None
    f = finalize(r, reviewers, adjudication=judge(r, "R3", "accept"), review_required=True, run_id="r")
    assert (f.result, f.basis, len(f.judgments)) == ("accepted", "adjudicator", 3)
    with pytest.raises(ValueError, match="abstention carries no value"):
        judge(r, "R1", "abstain", value=1.0)
    judge(r, "R1", "abstain", target=False)  # an independent annotator may also abstain


# --- finalize: extraction values -------------------------------------------------------


def test_extraction_corrections_compare_values():
    r = record()
    f = finalize(r, [judge(r, "R1", "correct", 1.18), judge(r, "R2", "correct", 1.18)], review_required=True, run_id="r")
    assert (f.result, f.value) == ("corrected", 1.18)
    assert finalize(r, [judge(r, "R1", "correct", 1.18), judge(r, "R2", "correct", 1.2)],
                    review_required=True, run_id="r") is None
    close = [judge(r, "R1", "correct", 1.18), judge(r, "R2", "correct", 1.1800001)]
    f = finalize(r, close, review_required=True, run_id="r", compare=tolerant_compare(rel_tol=1e-3))
    assert f.value == 1.18  # the first reviewer's value
    # a "correction" equal to the model's value is an acceptance
    f = finalize(r, [judge(r, "R1", "correct", 1.42), judge(r, "R2", "accept")], review_required=True, run_id="r")
    assert f.result == "accepted"
    # correcting to None means "not reported"
    f = finalize(r, [judge(r, "R1", "correct", None), judge(r, "R2", "correct", None)], review_required=True, run_id="r")
    assert (f.result, f.value) == ("corrected", None)


def test_judgments_must_be_about_this_output():
    r = record()
    with pytest.raises(ValueError, match="not this extraction"):
        finalize(r, [judge(r, "R1", "accept", key="sample_size"), judge(r, "R2", "accept")],
                 review_required=True, run_id="r")


# --- finalize: assertions and groundings ------------------------------------------------


def test_assertion_review():
    a = assertion()
    reject = [judge(a, "R1", "reject"), judge(a, "R2", "reject")]
    assert finalize(a, reject, review_required=True, run_id="r").result == "rejected"
    flipped = {**a.model_dump(mode="json"), "negated": True}
    f = finalize(a, [judge(a, "R1", "correct", flipped), judge(a, "R2", "correct", flipped)],
                 review_required=True, run_id="r")
    assert (f.result, f.value["negated"]) == ("corrected", True)
    same = {**a.model_dump(mode="json"), "subject": {"mention_id": "s", "text": "apoe4"}}  # same wording, case only
    assert finalize(a, [judge(a, "R1", "correct", same), judge(a, "R2", "accept")],
                    review_required=True, run_id="r").result == "accepted"
    with pytest.raises(ValueError, match="JSON object"):
        finalize(a, [judge(a, "R1", "correct", "wrong"), judge(a, "R2", "accept")], review_required=True, run_id="r")


def test_grounding_review():
    g = grounding(selected=None)
    hp = {"vocabulary": "HP", "concept_id": "HP:0000726", "concept_name": "Dementia"}
    f = finalize(g, [judge(g, "R1", "correct", hp), judge(g, "R2", "correct", hp)], review_required=True, run_id="r")
    assert (f.result, f.value["concept_id"], f.value["source"]) == ("corrected", "HP:0000726", "human")
    f = finalize(g, [judge(g, "R1", "correct", MONDO.model_dump()), judge(g, "R2", "correct", MONDO.model_dump())],
                 review_required=True, run_id="r")
    assert f.value["source"] is None  # a tool candidate keeps its own source
    resolved = grounding()
    f = finalize(resolved, [judge(resolved, "R1", "correct", None), judge(resolved, "R2", "correct", None)],
                 review_required=True, run_id="r")
    assert (f.result, f.value) == ("corrected", None)  # no suitable concept
    json.dumps(f.model_dump(mode="json"))


def test_grounding_must_name_the_mentions_document():
    m = ConceptMention(mention_id="m1", text="AD", span=EvidenceSpan(document_id="d1", start=0, end=2, text="AD"))
    check_grounding(grounding(), m)
    with pytest.raises(ValueError, match="names document"):
        check_grounding(grounding().model_copy(update={"document_id": "d2"}), m)
    check_grounding(grounding().model_copy(update={"document_id": None}), ConceptMention(mention_id="m1", text="AD"))


# --- comparators --------------------------------------------------------------------------


def test_comparators():
    assert normalized_compare("  Cohort  Study", "cohort study")
    assert normalized_compare(["UK", "US"], ["us", "uk"]) and not normalized_compare(["UK"], ["UK", "UK"])
    assert normalized_compare(2, 2.0) and not normalized_compare(True, 1) and not normalized_compare(None, "")
    assert not exact_compare(2, 2.0) and exact_compare("a", "a")
    assert tolerant_compare(abs_tol=0.01)([1.0, 2.0], [2.005, 1.0], None)
    assert not tolerant_compare(abs_tol=0.01)(1.0, 1.1, None)


def test_field_aware_comparator_gets_the_field():
    """Regression: finalize passed field=None to comparators, so field-aware rules never applied."""
    from litkit.schemas import ExtractionField

    def by_field(a, b, field):  # e.g. a study rule: hazard ratios agree to 2 decimals, everything else exactly
        if field is not None and field.name == "hazard_ratio":
            return round(a, 2) == round(b, 2)
        return a == b

    r = record()
    hr = ExtractionField(name="hazard_ratio", description="", type="number", cardinality="many")
    votes = [judge(r, "R1", "correct", 1.181), judge(r, "R2", "correct", 1.179)]
    f = finalize(r, votes, review_required=True, run_id="r", compare=by_field, field=hr)
    assert (f.result, f.value) == ("corrected", 1.181)
    assert finalize(r, votes, review_required=True, run_id="r", compare=by_field) is None  # no field: exact
    with pytest.raises(ValueError, match="not the field"):
        finalize(r, votes, review_required=True, run_id="r", field=hr.model_copy(update={"name": "dose"}))


def test_assertion_wording_uses_the_shared_text_normalization():
    a = assertion()
    full_width = {**a.model_dump(mode="json"), "subject": {"mention_id": "s", "text": "ＡＰＯＥ４"}}  # NFKC -> APOE4
    assert finalize(a, [judge(a, "R1", "correct", full_width), judge(a, "R2", "accept")],
                    review_required=True, run_id="r").result == "accepted"


def test_grounding_must_belong_to_the_given_documents_paper():
    from litkit.schemas import Document, Paper, Provenance

    doc_a = Document.from_abstract(Paper(paper_id="pA", title="AD"), Provenance(producer="t", run_id="r"))
    m = ConceptMention(mention_id="m1", text="AD")
    g = grounding().model_copy(update={"paper_id": "pA", "document_id": doc_a.document_id})
    check_grounding(g, m, document=doc_a)
    with pytest.raises(ValueError, match="is of paper pA"):
        check_grounding(g.model_copy(update={"paper_id": "pB"}), m, document=doc_a)  # claims paper B, cites A's doc
    with pytest.raises(ValueError, match="not " + doc_a.document_id):
        check_grounding(g.model_copy(update={"document_id": "other"}), m, document=doc_a)
