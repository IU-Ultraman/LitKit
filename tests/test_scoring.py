"""Scoring functions for extraction, normalization and preparation."""
import json
import math

import pytest
from conftest import prov

from litkit.compare import tolerant_compare
from litkit.evaluation import load_benchmark, score_extraction, score_normalization, summarize_preparation
from litkit.results import Failure, StepResult
from litkit.schemas import (
    DedupResult,
    EvidenceSpan,
    ExtractionField,
    ExtractionForm,
    ExtractionRecord,
    Grounding,
    NormalizationLabel,
    NormalizedConcept,
    Paper,
    RetrievalResult,
    SearchResult,
    SearchRun,
)

FORM = ExtractionForm(form_id="f", version=1, status="confirmed", fields=[
    ExtractionField(name="design", description="", type="text"),
    ExtractionField(name="hr", description="", type="number", cardinality="many"),
])


def rec(rid, field, value, doc="full", ev=None, occurrence=None):
    spans = [EvidenceSpan(document_id=doc, start=s, end=e, text="x" * (e - s)) for s, e in (ev or [])]
    return ExtractionRecord(record_id=rid, paper_id="p1", document_id=doc, form_id="f", form_version=1, field=field,
                            value=value, status="reported" if value is not None else "not_reported",
                            occurrence=occurrence or {}, evidence=spans, provenance=prov())


# --- extraction ---------------------------------------------------------------------


def test_extraction_counts_and_not_reported_rules():
    gold = [rec("g1", "design", "RCT"), rec("g2", "hr", 1.42), rec("g3", "hr", 1.18)]
    pred = [rec("p1", "design", "rct"), rec("p2", "hr", 1.42), rec("p3", "hr", 2.0)]
    r = score_extraction(pred, gold, FORM, run_id="e")
    assert (r.overall.tp, r.overall.fp, r.overall.fn) == (2, 1, 1)
    assert (r.per_field["design"].f1, r.missed, r.spurious) == (1.0, ["g3"], ["p3"])
    # both "not reported": correct, not counted; gold not reported + predicted value: FP;
    # gold value + predicted not reported: FN
    r = score_extraction([rec("p1", "design", None), rec("p2", "hr", 1.0)],
                         [rec("g1", "design", None), rec("g2", "hr", None)], FORM, run_id="e")
    assert (r.agreed_not_reported, r.overall.tp, r.overall.fp, r.overall.fn) == (1, 0, 1, 0)
    r = score_extraction([rec("p1", "hr", None)], [rec("g1", "hr", 1.0)], FORM, run_id="e")
    assert (r.overall.fp, r.overall.fn) == (0, 1)


def test_extraction_groups_by_document():
    """Same paper, abstract and full text: a value from the abstract does not match full-text gold."""
    r = score_extraction([rec("p1", "design", "RCT", doc="abstract")], [rec("g1", "design", "RCT", doc="full")],
                         FORM, run_id="e")
    assert (r.overall.tp, r.missed, r.spurious) == (0, ["g1"], ["p1"])


def test_extraction_uses_maximum_matching_not_greedy():
    """With a tolerance, pairing gold 1.00 with 1.03 first (in input order) would leave
    1.04 unmatched; the maximum matching pairs 1.00-0.99 and 1.04-1.03."""
    gold = [rec("g1", "hr", 1.00), rec("g2", "hr", 1.04)]
    pred = [rec("p1", "hr", 1.03), rec("p2", "hr", 0.99)]
    r = score_extraction(pred, gold, FORM, run_id="e", compare=tolerant_compare(abs_tol=0.05))
    assert (r.overall.tp, r.overall.fn) == (2, 0)


def test_extraction_record_level_matcher():
    gold = [rec("g1", "hr", 1.42, occurrence={"timepoint": "6m"})]
    pred = [rec("p1", "hr", 1.42, occurrence={"timepoint": "12m"})]
    assert score_extraction(pred, gold, FORM, run_id="e").overall.tp == 1  # default: value only

    def strict(g, p, field):
        return g.value == p.value and g.occurrence == p.occurrence

    assert score_extraction(pred, gold, FORM, run_id="e", match=strict).overall.tp == 0


def test_extraction_evidence_match_and_input_checks():
    gold = [rec("g1", "design", "RCT", ev=[(0, 10)]), rec("g2", "hr", 1.4, ev=[(20, 30)]), rec("g3", "hr", 2.0)]
    pred = [rec("p1", "design", "RCT", ev=[(5, 12)]), rec("p2", "hr", 1.4, ev=[(40, 45)]), rec("p3", "hr", 2.0)]
    assert score_extraction(pred, gold, FORM, run_id="e").evidence_match == 0.5  # g3 has no gold evidence
    with pytest.raises(ValueError, match="not f v1"):
        score_extraction([rec("p", "design", "x").model_copy(update={"form_version": 2})], [], FORM, run_id="e")
    with pytest.raises(ValueError, match="not in the form"):
        score_extraction([], [rec("g", "dose", 5.0)], FORM, run_id="e")
    with pytest.raises(ValueError, match="duplicate record_id"):
        score_extraction([rec("p", "design", "a"), rec("p", "hr", 1.0)], [], FORM, run_id="e")


# --- normalization --------------------------------------------------------------------

A, B, C = (NormalizedConcept(vocabulary="MONDO", concept_id=f"MONDO:{i}", concept_name=n)
           for i, n in ((1, "a"), (2, "b"), (3, "c")))


def ground(mid, candidates, selected):
    return Grounding(grounding_id=mid, paper_id="p1", mention_id=mid, candidates=candidates, selected=selected,
                     provenance=prov())


def label(mid, concepts):
    return NormalizationLabel(mention_id=mid, paper_id="p1", mention="m", context="m", concepts=concepts,
                              annotator="x")


def test_normalization_scores():
    pred = [
        ground("m1", [A, B], A),  # correct, A at rank 1
        ground("m2", [B.model_copy(update={"score": 0.9}), C, A.model_copy(update={"score": 0.99})], B),  # A at rank 3
        ground("m3", [B], None),  # gold: no suitable concept -> correct abstention
        ground("m9", [A], A),  # no gold
    ]
    gold = [label("m1", [A]), label("m2", [A]), label("m3", []), label("m4", [A])]
    r = score_normalization(pred, gold, run_id="n", k=(1, 3))
    assert (r.n_gold, r.n_aligned, r.coverage) == (4, 3, 0.75)
    assert (r.accuracy, r.errors) == (2 / 3, ["m2"])
    # recall over m1, m2 only (m3 has no gold concept); rank order kept, score ignored
    assert r.candidate_recall == {1: 0.5, 3: 1.0}
    assert r.resolved_rate == 2 / 3
    assert (r.missing, r.spurious) == (["m4"], ["m9"])


def test_normalization_reports_coverage_for_sparse_predictions():
    gold = [label(f"m{i}", [A]) for i in range(100)]
    r = score_normalization([ground("m0", [A], A)], gold, run_id="n")
    assert (r.accuracy, r.coverage, len(r.missing)) == (1.0, 0.01, 99)  # 100% on 1 of 100: visible
    with pytest.raises(ValueError, match="duplicate mention_id"):
        score_normalization([ground("m0", [A], A)] * 2, gold, run_id="n")
    empty = score_normalization([], [], run_id="n")
    assert math.isnan(empty.coverage) and math.isnan(empty.accuracy)


# --- preparation ----------------------------------------------------------------------


def test_preparation_summary():
    run = SearchRun(source="pubmed", query="q", run_at="2026-11-03", n_results=120, paper_ids=["a", "b", "c"],
                    provenance=prov())
    search = SearchResult(run=run, papers=[Paper(paper_id=x, title=x) for x in "abc"])
    retrievals = [RetrievalResult(paper_id="a", status="needs_upload", provenance=prov()),
                  RetrievalResult(paper_id="b", status="not_retrieved", provenance=prov())]
    parse = StepResult(step="parse", run_id="r", failures=[
        Failure(item_id="a", stage="input", error_type="NotParseable", message="status needs_upload"),
        Failure(item_id="c", stage="implementation", error_type="ValueError", message="bad XML"),
    ])
    r = summarize_preparation(run_id="s", searches=[search], dedup=DedupResult(papers=[], merged={"a": ["z"]}),
                              retrievals=retrievals, parse=parse)
    assert (r.hits, r.records, r.duplicates_removed) == (120, 3, 1)
    assert (r.retrieval, r.retrieval_rate) == ({"retrieved": 0, "needs_upload": 1, "not_retrieved": 1}, 0.0)
    assert r.parse_rate == 0.0  # 0 parsed of 1 attempted; the input failure is not an attempt
    assert summarize_preparation(run_id="s").parse_rate is None


# --- benchmark ------------------------------------------------------------------------


def test_benchmark_loads_extraction_and_normalization_gold(tmp_path):
    d = tmp_path / "b"
    d.mkdir()
    (d / "papers.jsonl").write_text(Paper(paper_id="p1", title="t").model_dump_json() + "\n")
    (d / "extraction_form.json").write_text(FORM.model_dump_json())
    (d / "extraction_gold.jsonl").write_text("\n".join(r.model_dump_json() for r in
                                                       (rec("g1", "hr", 1.42), rec("g2", "hr", 1.18))))
    (d / "normalization_gold.jsonl").write_text(label("m1", [A]).model_dump_json())
    b = load_benchmark("b", tmp_path)
    assert b.supports() == ["extraction", "normalization"] and len(b.extraction_gold) == 2
    (d / "extraction_gold.jsonl").write_text(rec("g1", "dose", 5.0).model_dump_json())
    (d / "normalization_gold.jsonl").write_text("\n".join([label("m1", [A]).model_dump_json()] * 2))
    with pytest.raises(ValueError) as e:
        load_benchmark("b", tmp_path)
    assert "not in extraction_form.json" in str(e.value) and "duplicate mention_id" in str(e.value)
    json.dumps(b.model_dump(mode="json"))


# --- classification -------------------------------------------------------------------


def test_classification_single_label(screening_task):
    from conftest import decision

    from litkit.evaluation import score_classification

    task = screening_task.model_copy(update={"reasons_required_for": []})
    pred = [decision(task, "include", paper_id="a"), decision(task, "exclude", paper_id="b"),
            decision(task, "exclude", paper_id="c"), decision(task, "include", paper_id="z")]
    gold = {"a": "include", "b": "exclude", "c": "include", "d": "include"}  # e.g. read from a CSV
    r = score_classification(pred, gold, task, run_id="c")
    assert (r.n_gold, r.n_aligned, r.coverage) == (4, 3, 0.75)
    assert (r.accuracy, r.errors, r.missing, r.spurious) == (2 / 3, ["c"], ["d"], ["z"])
    assert r.sensitivity == 0.5  # gold includes a and c; c was excluded
    assert r.kappa == pytest.approx(0.4)  # observed 2/3, expected 4/9
    assert r.prf is None


def test_classification_multi_label_and_input_checks():
    from conftest import decision

    from litkit.evaluation import score_classification
    from litkit.schemas import ClassificationTask

    task = ClassificationTask(task_id="study-type", input="abstract", instructions="",
                              labels=["sr", "ma", "cohort"], multi_label=True)
    pred = [decision(task, ["sr", "ma"], paper_id="a"), decision(task, ["sr"], paper_id="b")]
    r = score_classification(pred, {"a": ["ma", "sr"], "b": ["cohort"]}, task, run_id="c")
    assert (r.kappa, r.accuracy, r.errors) == (None, 0.5, ["b"])
    assert (r.prf.tp, r.prf.fp, r.prf.fn) == (2, 1, 1)
    with pytest.raises(ValueError, match="gold for b"):
        score_classification(pred, {"b": "case report"}, task, run_id="c")
    with pytest.raises(ValueError, match="more than one decision"):
        score_classification(pred + pred[:1], {}, task, run_id="c")
    other = task.model_copy(update={"instructions": "revised"})
    with pytest.raises(ValueError, match="decision is for task"):
        score_classification(pred, {}, other, run_id="c")


def test_classification_gold_from_a_benchmark():
    from pathlib import Path

    from conftest import decision

    from litkit.evaluation import score_classification

    b = load_benchmark("example", Path(__file__).resolve().parents[1] / "data")
    task = b.tasks["abstract-screening"]
    gold = b.gold("classification", task.task_id, exclude={"unsure"})
    pred = [decision(task, labels[0], paper_id=p) for p, labels in gold.items()]
    r = score_classification(pred, gold, task, run_id="c")
    assert (r.accuracy, r.coverage, r.sensitivity) == (1.0, 1.0, 1.0)
