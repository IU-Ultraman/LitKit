"""Real samples from both pipelines become valid LitKit records: built by the sample
adapters (tests/conformance), serialized, read back unchanged, and passing LitKit's own
checks (evidence.check, classification.check, review.finalize_classification)."""
import json
from pathlib import Path

import pytest
from conformance import adkg, prisma_arp
from pydantic import BaseModel

from litkit import evidence
from litkit.classification import check
from litkit.review import finalize_classification, select_for_review
from litkit.schemas import Document, Provenance

FIX = Path(__file__).parent / "fixtures"
A, P = FIX / "adkg", FIX / "prisma-arp"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def roundtrip(obj: BaseModel) -> BaseModel:
    back = type(obj).model_validate_json(obj.model_dump_json())
    assert back == obj
    return back


# --- ad-kg ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def adkg_doc() -> Document:
    return roundtrip(adkg.document(json.loads((A / "doc.json").read_text())))


def test_adkg_document_keeps_structure(adkg_doc):
    raw = json.loads((A / "doc.json").read_text())
    assert adkg_doc.text == raw["text"]
    assert [t.id for _, _, t in adkg_doc.sentences()] == [
        t["id"] for s in raw["sections"] for p in s["paragraphs"] for t in p["sentences"]
    ]
    assert len(adkg_doc.citations) == len(raw["citations"]) and len(adkg_doc.references) == len(raw["references"])
    assert adkg_doc.licence.startswith("https://creativecommons.org/licenses/by/4.0/")


def test_adkg_findings_become_assertions_with_sentence_evidence(adkg_doc):
    findings = _jsonl(A / "findings_verified.jsonl")
    assertions = [roundtrip(adkg.assertion(f, adkg_doc)) for f in findings]
    for f, a in zip(findings, assertions, strict=True):
        for span in a.evidence:
            evidence.check(span, adkg_doc)
            assert set(span.sentence_ids) <= set(f["sentence_ids"])
        # a finding may cite context sentences its quotes do not cover (e.g. what "it" refers to)
        assert a.extensions["ad-kg"]["sentence_ids"] == f["sentence_ids"]
        assert a.negated == f["negated"]
        assert a.extensions["ad-kg"]["certainty"] == f["certainty"]
    assert any(a.negated for a in assertions) and any(len(a.evidence) > 1 for a in assertions)


def test_adkg_study_type_is_a_metadata_only_multi_label_classification():
    st = json.loads((A / "study.json").read_text())
    c = roundtrip(adkg.study_type(st, doc=None))
    check(c, adkg.STUDY_TYPE)
    assert c.document_id is None
    assert c.labels == ["systematic_review", "meta_analysis"]


def test_adkg_eligibility_cites_located_evidence():
    [review] = _jsonl(A / "reviews.jsonl")
    paper = roundtrip(adkg.paper(review))
    abstract_doc = Document.from_abstract(paper, Provenance(producer="search-record", run_id="r"))
    c = roundtrip(adkg.eligibility(review, abstract_doc))
    check(c, adkg.REVIEW_TYPE)
    assert c.labels == ["sr_and_ma"] and c.extensions["ad-kg"]["eligible"] is True
    [span] = c.evidence
    evidence.check(span, abstract_doc)


def test_adkg_grounding():
    atomic, unresolved = (roundtrip(adkg.grounding(g)) for g in _jsonl(A / "grounding.jsonl"))
    assert atomic.selected is not None and atomic.selected.concept_id == atomic.extensions["ad-kg"]["decision"]["curie"]
    assert unresolved.selected is None and unresolved.extensions["ad-kg"]["decision"]["kind"] == "unresolved"


# --- PRISMA-ARP ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def prisma():
    t = roundtrip(prisma_arp.task(P / "criteria.md", "abstract"))
    papers = {p.paper_id: roundtrip(p) for p in map(prisma_arp.paper, json.loads((P / "all_records_dedup.json").read_text()))}
    docs = {pid: Document.from_abstract(p, Provenance(producer="search-record", run_id="r")) for pid, p in papers.items()}
    decisions = {
        r["paper_id"]: roundtrip(prisma_arp.screening(r, t, docs[r["paper_id"]]))
        for r in _jsonl(P / "abstract_screening.jsonl")
    }
    return t, papers, docs, decisions


def test_prisma_criteria_become_a_task(prisma):
    t, *_ = prisma
    assert [c.id for c in t.criteria] == ["I1", "I2", "I3", "E1", "E2"]
    assert "biobanks productive" in t.instructions and "PCC" in t.instructions


def test_prisma_dual_reviewer_judge_records(prisma):
    t, _, _, decisions = prisma
    for d in decisions.values():
        check(d, t)
    editorial = decisions["PMID:1003"]
    assert editorial.labels == ["exclude"] and editorial.failed_criteria == ["E1"]
    assert [c.provenance.producer.rsplit(".", 1)[1] for c in editorial.components] == [
        "reviewer_a", "reviewer_b", "reviewer_a_post", "reviewer_b_post", "judge"]
    assert editorial.extensions["prisma-arp"]["pathway"] == "judge-resolved"


def test_prisma_review_queue_and_consensus_match_prisma(prisma):
    """LitKit finalizes the flagged paper the way PRISMA did (abstract_screening_final.jsonl)."""
    t, _, _, decisions = prisma
    routed = select_for_review(list(decisions.values()), t, threshold=0.8)
    assert [d.paper_id for d in routed] == ["PMID:1005"]  # PRISMA flagged only this one
    humans = [roundtrip(prisma_arp.human(h, t)) for h in _jsonl(P / "abstract_screening_human.jsonl")]
    final = finalize_classification(decisions["PMID:1005"], humans, None, t, threshold=0.8, run_id="r")
    [expected] = _jsonl(P / "abstract_screening_final.jsonl")
    assert final.labels == [expected["final_decision"]] and expected["consensus_path"] == "R1_R2_agree"
    assert final.basis == "human" and final.source_judgment_ids == [h.judgment_id for h in humans]
    # confident model decisions finalize without people, as PRISMA's LLM_auto path does
    auto = finalize_classification(decisions["PMID:1001"], [], None, t, threshold=0.8, run_id="r")
    assert auto.labels == ["include"] and auto.basis == "model-auto"


def test_prisma_extraction_record(prisma):
    _, _, docs, _ = prisma
    form = roundtrip(prisma_arp.extraction_form(P / "extraction-form-v1.md"))
    assert [(f.name, f.type) for f in form.fields] == [("sample_size", "number"), ("population_age", "text")]
    [rec] = _jsonl(P / "extraction_training.jsonl")
    r = roundtrip(prisma_arp.extraction(rec, form, docs[rec["paper_id"]]))
    assert r.value == 100000.0 and len(r.components) == 2
    [span] = r.evidence
    evidence.check(span, docs[rec["paper_id"]])
    assert span.text == "Sequencing 100000 adult samples"


# --- entry points on the samples --------------------------------------------------------
# A "replay" implementation returns what a pipeline produced, so the step's validation
# runs on real pipeline output.


class Replay:
    strategy = "replay"

    def __init__(self, by_key, vocabularies=frozenset()):
        self.by_key, self.vocabularies = by_key, set(vocabularies)

    def classify(self, paper, document, task):
        return self.by_key[paper.paper_id]

    def extract(self, document, *rest):
        return self.by_key[document.document_id]

    def normalize(self, mention, document):
        return self.by_key[mention.mention_id]


def test_prisma_through_classify_and_extract(prisma):
    from litkit.classification import classify
    from litkit.extraction import extract

    t, papers, docs, decisions = prisma
    run = "prisma-sample"  # the run id the adapter stamps
    r = classify([papers[p] for p in decisions], t, Replay(decisions), run_id=run, documents=docs)
    assert len(r.outputs) == 3 and not r.failures
    form = prisma_arp.extraction_form(P / "extraction-form-v1.md")
    [rec] = _jsonl(P / "extraction_training.jsonl")
    doc = docs[rec["paper_id"]]
    e = extract([doc], form, Replay({doc.document_id: [prisma_arp.extraction(rec, form, doc)]}), run_id=run)
    assert len(e.outputs) == 1 and not e.failures


def test_adkg_through_classify_extract_and_normalize(adkg_doc):
    from litkit.classification import classify
    from litkit.extraction import extract_assertions
    from litkit.normalization import normalize
    from litkit.schemas import ConceptMention

    run = "adkg-sample"
    paper = adkg.paper(json.loads((A / "meta.json").read_text()))
    st = adkg.study_type(json.loads((A / "study.json").read_text()), doc=None)
    r = classify([paper], adkg.STUDY_TYPE, Replay({paper.paper_id: st}), run_id=run)  # metadata only
    assert r.outputs[0].document_id is None and not r.failures

    assertions = [adkg.assertion(f, adkg_doc) for f in _jsonl(A / "findings_verified.jsonl")]
    a = extract_assertions([adkg_doc], Replay({adkg_doc.document_id: assertions}), run_id=run)
    assert len(a.outputs) == 6 and not a.failures

    groundings = [adkg.grounding(g) for g in _jsonl(A / "grounding.jsonl")]
    mentions = [ConceptMention(mention_id=g.mention_id, text=g.extensions["ad-kg"]["text"]) for g in groundings]
    vocabularies = {c.vocabulary for g in groundings for c in g.candidates}  # ad-kg searches several ontologies
    n = normalize(mentions, Replay({g.mention_id: g for g in groundings}, vocabularies), run_id=run)
    assert len(n.outputs) == 2 and not n.failures, n.failures


def test_review_round_trip_on_both_samples(prisma):
    """ReviewItem -> HumanJudgment built from it -> finalize, on real pipeline outputs."""
    from litkit.review import create_review_items, finalize
    from litkit.schemas import HumanJudgment

    def answer(item, reviewer, action, value=None):
        return HumanJudgment(reviewer=reviewer, purpose="correction", subject_kind=item.subject_kind,
                             paper_id=item.paper_id, subject_key=item.subject_key, target_id=item.target_id,
                             action=action, value=value, saw_model_output=True)

    # ad-kg: the unresolved grounding is queued; two reviewers pick the same concept
    atomic, unresolved = (adkg.grounding(g) for g in _jsonl(A / "grounding.jsonl"))
    [item] = create_review_items([atomic, unresolved])
    assert (item.target_id, item.reason) == (unresolved.grounding_id, ["unresolved"])
    concept = {"vocabulary": "MONDO", "concept_id": "MONDO:0004975", "concept_name": "Alzheimer disease"}
    f = finalize(unresolved, [answer(item, "R1", "correct", concept), answer(item, "R2", "correct", concept)],
                 review_required=True, run_id="review-1")
    assert (f.result, f.basis, f.value["source"]) == ("corrected", "reviewer_consensus", "human")
    assert finalize(atomic, [], review_required=False, run_id="review-1").result == "accepted"

    # PRISMA-ARP: its extraction record (high confidence) is not queued; an adjudicator can still correct it
    _, _, docs, _ = prisma
    form = prisma_arp.extraction_form(P / "extraction-form-v1.md")
    [rec] = _jsonl(P / "extraction_training.jsonl")
    r = prisma_arp.extraction(rec, form, docs[rec["paper_id"]])
    assert create_review_items([r], threshold=0.8) == []
    item_like = create_review_items([r], threshold=0.95)[0]  # a stricter threshold queues it
    f = finalize(r, [], adjudication=answer(item_like, "R1", "correct", 100000), review_required=True, run_id="review-1")
    assert (f.result, f.value) == ("accepted", 100000.0)  # same number: a confirmation, not a correction


def test_scoring_accepts_both_pipelines_outputs(prisma):
    """The scorers take pipeline outputs as they are (no re-run)."""
    from litkit.evaluation import score_extraction, score_normalization
    from litkit.schemas import NormalizationLabel

    _, _, docs, _ = prisma
    form = prisma_arp.extraction_form(P / "extraction-form-v1.md")
    [rec] = _jsonl(P / "extraction_training.jsonl")
    pred = prisma_arp.extraction(rec, form, docs[rec["paper_id"]])
    gold = pred.model_copy(update={"record_id": "gold-1", "value": 100000})  # a person's value, int vs float
    r = score_extraction([pred], [gold], form, run_id="eval-1")
    assert (r.overall.f1, r.evidence_match) == (1.0, 1.0)

    atomic, unresolved = (adkg.grounding(g) for g in _jsonl(A / "grounding.jsonl"))
    labels = [NormalizationLabel(mention_id=atomic.mention_id, paper_id=atomic.paper_id,
                                 mention=atomic.extensions["ad-kg"]["text"],
                                 context=atomic.extensions["ad-kg"]["text"], concepts=[atomic.selected], annotator="x"),
              NormalizationLabel(mention_id=unresolved.mention_id, paper_id=unresolved.paper_id,
                                 mention=unresolved.extensions["ad-kg"]["text"],
                                 context=unresolved.extensions["ad-kg"]["text"], concepts=[], annotator="x")]
    n = score_normalization([atomic, unresolved], labels, run_id="eval-1")
    assert (n.accuracy, n.coverage, n.candidate_recall[1]) == (1.0, 1.0, 1.0)


def test_score_prisma_decisions_against_spreadsheet_gold(prisma):
    """Decisions a pipeline already made, scored against gold labels read from a sheet."""
    from litkit.evaluation import score_classification

    t, _, _, decisions = prisma
    gold = {"PMID:1001": "include", "PMID:1003": "exclude", "PMID:1005": "include"}
    r = score_classification(list(decisions.values()), gold, t, run_id="eval-1")
    assert (r.coverage, r.accuracy, r.errors) == (1.0, 2 / 3, ["PMID:1005"])  # the model said unsure
    assert r.sensitivity == 1.0  # "unsure" keeps the paper, so no include is lost
