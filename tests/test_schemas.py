import pytest
from conftest import decision, prov
from pydantic import ValidationError

from litkit.classification import check
from litkit.schemas import (
    Artifact,
    ClassificationTask,
    DedupResult,
    ExtractionField,
    ExtractionForm,
    HumanJudgment,
    Paper,
    RetrievalResult,
)

MAIN = Artifact(role="main", format="jats-xml", path="a.xml", sha256="0" * 64)


def test_study_type_is_a_classification_task_without_criteria():
    task = ClassificationTask(
        task_id="study-type",
        input="abstract",
        instructions="Classify the study design.",
        labels=["SEVCO:01003", "SEVCO:01010"],
        vocabulary="SEVCO",
    )
    check(decision(task, "SEVCO:01003"), task)


def test_task_rejects_labels_it_does_not_have():
    with pytest.raises(ValidationError, match="not among labels"):
        ClassificationTask(task_id="t", input="abstract", instructions="", labels=["a", "b"], abstain_label="c")
    with pytest.raises(ValidationError, match="needs criteria"):
        ClassificationTask(task_id="t", input="abstract", instructions="", labels=["a", "b"], reasons_required_for=["a"])


def test_check_enforces_task_rules(screening_task):
    check(decision(screening_task, "exclude", failed_criteria=["E1"]), screening_task)
    with pytest.raises(ValueError, match="require failed_criteria"):
        check(decision(screening_task, "exclude"), screening_task)
    with pytest.raises(ValueError, match="unknown criteria"):
        check(decision(screening_task, "exclude", failed_criteria=["E9"]), screening_task)
    with pytest.raises(ValueError, match="not among"):
        check(decision(screening_task, "maybe"), screening_task)
    other = screening_task.model_copy(update={"instructions": "revised"})
    with pytest.raises(ValueError, match="decision is for task"):
        check(decision(screening_task, "include"), other)


def test_check_validates_components(screening_task):
    a = decision(screening_task, "include")
    b = decision(screening_task, "exclude")  # no reasons: invalid component
    with pytest.raises(ValueError, match="require failed_criteria"):
        check(decision(screening_task, "include", components=[a, b]), screening_task)


def test_retrieval_needs_exactly_one_main_file():
    supplement = MAIN.model_copy(update={"role": "supplement", "format": "table"})
    RetrievalResult(paper_id="p", status="retrieved", source="pmc-oa", artifacts=[MAIN, supplement], provenance=prov())
    with pytest.raises(ValidationError, match="exactly one main"):
        RetrievalResult(paper_id="p", status="retrieved", source="pmc-oa", artifacts=[supplement], provenance=prov())
    with pytest.raises(ValidationError, match="must not list artifacts"):
        RetrievalResult(paper_id="p", status="needs_upload", artifacts=[MAIN], provenance=prov())


def test_human_judgment_rules():
    base = {"reviewer": "R1", "purpose": "correction", "paper_id": "p", "saw_model_output": True}
    HumanJudgment(**base, subject_kind="extraction", subject_key="n", target_id="x", action="correct", value=42)
    with pytest.raises(ValidationError, match="needs the target_id"):
        HumanJudgment(**base, subject_kind="extraction", subject_key="n", action="accept")
    with pytest.raises(ValidationError, match="only apply to classification"):
        HumanJudgment(**base, subject_kind="extraction", subject_key="n", value=1, failed_criteria=["E1"])


def test_extraction_form_and_dedup():
    with pytest.raises(ValidationError, match="duplicate field"):
        ExtractionForm(form_id="f", version=1, fields=[ExtractionField(name="n", description="")] * 2)
    r = DedupResult(papers=[Paper(paper_id="a", title="t")], merged={"a": ["b", "c"]})
    assert r.n_removed == 2


STUDY_TYPE = ClassificationTask(
    task_id="study-type",
    input="abstract",
    instructions="Classify the study design.",
    labels=["systematic_review", "meta_analysis", "cohort", "unclear"],
    multi_label=True,
    abstain_label="unclear",
)


def test_multi_label_and_metadata_only_decisions():
    d = decision(STUDY_TYPE, ["systematic_review", "meta_analysis"], document_id=None)
    check(d, STUDY_TYPE)
    assert d.document_id is None
    with pytest.raises(ValueError, match="cannot be combined"):
        check(decision(STUDY_TYPE, ["unclear", "cohort"]), STUDY_TYPE)
    with pytest.raises(ValueError, match="duplicate labels"):
        check(decision(STUDY_TYPE, ["cohort", "cohort"]), STUDY_TYPE)
    with pytest.raises(ValueError, match="has 2 labels"):
        _ = d.label


def test_single_label_task_rejects_several_labels(screening_task):
    with pytest.raises(ValueError, match="takes one label"):
        check(decision(screening_task, ["include", "unsure"]), screening_task)


def test_extensions_are_per_record_and_round_trip(screening_task):
    a, b = decision(screening_task, "include"), decision(screening_task, "include")
    a.extensions["prisma-arp"] = {"pathway": "dual-agree"}
    assert b.extensions == {}
    back = type(a).model_validate_json(a.model_dump_json())
    assert back.extensions == {"prisma-arp": {"pathway": "dual-agree"}}


def test_assertion_polarity():
    from litkit.schemas import ConceptMention, EvidenceAssertion, EvidenceSpan

    span = EvidenceSpan(document_id="d", start=0, end=4, text="APOE")
    a = EvidenceAssertion(
        assertion_id="a1", paper_id="p",
        subject=ConceptMention(mention_id="m1", text="APOE"), predicate="biolink:associated_with",
        object=ConceptMention(mention_id="m2", text="tau"), evidence=[span], negated=True, provenance=prov(),
    )
    assert EvidenceAssertion.model_validate_json(a.model_dump_json()).negated is True


# --- SearchRun dates ---------------------------------------------------------------

SEARCH = {"source": "pubmed", "query": "q", "n_results": 1, "paper_ids": ["p1"], "provenance": prov()}


@pytest.mark.parametrize(
    ("run_at", "stored"),
    [
        ("2024-03-01", "2024-03-01"),
        ("2024-03-01T00:00:00Z", "2024-03-01T00:00:00Z"),  # midnight is kept as a time
        ("2026-09-15T14:00:00-04:00", "2026-09-15T14:00:00-04:00"),
    ],
)
def test_search_run_keeps_run_time_as_given(run_at, stored):
    from litkit.schemas import SearchRun

    run = SearchRun(**SEARCH, run_at=run_at)
    assert run.model_dump(mode="json")["run_at"] == stored
    assert SearchRun.model_validate_json(run.model_dump_json()) == run


@pytest.mark.parametrize("bad", ["2024-03-01T00:00:00", "last spring", "20240301", "2024-3-1"])
def test_search_date_limits_accept_only_dates(bad):
    from litkit.schemas import SearchRun

    SearchRun(**SEARCH, run_at="2024-03-01", date_from="2020-01-01", date_to="2024-12-31")
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        SearchRun(**SEARCH, run_at="2024-03-01", date_from=bad)
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        SearchRun(**SEARCH, run_at="2024-03-01", date_to=bad)


def test_search_run_rejects_unparseable_run_time():
    from litkit.schemas import SearchRun

    with pytest.raises(ValidationError):
        SearchRun(**SEARCH, run_at="last spring")
