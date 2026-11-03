import pytest
from conftest import decision

from litkit.review import create_review_items, finalize_classification, select_for_review, stale
from litkit.schemas import HumanJudgment


def human(task, reviewer, value=None, *, target=None, action=None, failed=(), paper_id="p1"):
    return HumanJudgment(
        reviewer=reviewer,
        purpose="correction",
        subject_kind="classification",
        paper_id=paper_id,
        subject_key=task.task_id,
        context_hash=task.hash(),
        target_id=target,
        action=action,
        value=value,
        failed_criteria=list(failed),
        saw_model_output=target is not None,
    )


def test_confident_model_decides_alone(screening_task):
    d = decision(screening_task, "include", confidence=0.95)
    f = finalize_classification(d, [], None, screening_task, threshold=0.8, run_id="r")
    assert (f.labels, f.basis, f.source_decision_id) == (["include"], "model-auto", d.decision_id)


def test_routed_decision_waits_for_humans(screening_task):
    d = decision(screening_task, "unsure", confidence=0.99)
    assert select_for_review([d], screening_task, 0.8) == [d]
    assert finalize_classification(d, [], None, screening_task, 0.8, "r") is None


def test_agreeing_humans_and_accept_keep_model_reasons(screening_task):
    d = decision(screening_task, "exclude", confidence=0.5, failed_criteria=["E1"])
    a = human(screening_task, "R1", target=d.decision_id, action="accept")
    b = human(screening_task, "R2", target=d.decision_id, action="accept")
    f = finalize_classification(d, [a, b], None, screening_task, 0.8, "r")
    assert (f.labels, f.basis, f.failed_criteria) == (["exclude"], "human", ["E1"])
    assert f.source_judgment_ids == [a.judgment_id, b.judgment_id]


def test_disagreement_needs_adjudication(screening_task):
    d = decision(screening_task, "include", confidence=0.5)
    a = human(screening_task, "R1", "include")
    b = human(screening_task, "R2", "exclude", failed=["E1"])
    assert finalize_classification(d, [a, b], None, screening_task, 0.8, "r") is None
    unsure = human(screening_task, "R3", "unsure")
    assert finalize_classification(d, [a, b], unsure, screening_task, 0.8, "r") is None
    r3 = human(screening_task, "R3", "exclude", failed=["E1"])
    f = finalize_classification(d, [a, b], r3, screening_task, 0.8, "r")
    assert (f.labels, f.basis, f.failed_criteria) == (["exclude"], "adjudicated", ["E1"])


def test_final_exclusion_without_reasons_is_an_error(screening_task):
    d = decision(screening_task, "include", confidence=0.5)
    a = human(screening_task, "R1", "exclude")
    with pytest.raises(ValueError, match="require failed_criteria"):
        finalize_classification(d, [a], None, screening_task, 0.8, "r")


def test_judgments_for_other_papers_or_versions_are_rejected(screening_task):
    d = decision(screening_task, "include", confidence=0.5)
    with pytest.raises(ValueError, match="expected"):
        finalize_classification(d, [human(screening_task, "R1", "include", paper_id="p2")], None, screening_task, 0.8, "r")
    revised = screening_task.model_copy(update={"instructions": "revised"})
    assert stale([d], revised) == [d]


def test_human_label_sets_follow_the_task_rule(screening_task):
    """Regression: a reviewer could finalize ["include", "exclude"] on a single-label task."""
    d = decision(screening_task, "include", confidence=0.5)
    both = human(screening_task, "R1", ["include", "exclude"])
    with pytest.raises(ValueError, match="takes one label"):
        finalize_classification(d, [both], None, screening_task, 0.8, "r")
    with pytest.raises(ValueError, match="takes one label"):  # as adjudication too
        finalize_classification(d, [], human(screening_task, "R3", ["include", "unsure"]), screening_task, 0.8, "r")
    with pytest.raises(ValueError, match="duplicate labels"):
        finalize_classification(d, [human(screening_task, "R1", ["include", "include"])], None, screening_task, 0.8, "r")
    # a one-element list is the same as the label itself
    f = finalize_classification(d, [human(screening_task, "R1", ["include"]), human(screening_task, "R2", "include")],
                                None, screening_task, 0.8, "r")
    assert f.labels == ["include"]


def test_create_review_items_are_references(screening_task):
    sure = decision(screening_task, "include", paper_id="p1", confidence=0.95)
    unsure = decision(screening_task, "unsure", paper_id="p2", confidence=0.3)
    unscored = decision(screening_task, "include", paper_id="p3")
    items = create_review_items([sure, unsure, unscored], screening_task, threshold=0.8)
    assert [(i.paper_id, i.reason) for i in items] == [("p2", ["abstain", "low_confidence"]), ("p3", ["no_confidence"])]
    item = items[0]
    assert (item.target_id, item.subject_key, item.context_hash) == (unsure.decision_id, "fulltext-screening", screening_task.hash())
    # the answer comes back as a HumanJudgment built from the item, and finalizes
    h = human(screening_task, "R1", target=item.target_id, action="correct", value="include", paper_id=item.paper_id)
    assert finalize_classification(unsure, [h], None, screening_task, 0.8, "r").labels == ["include"]


def test_file_based_queue_functions_are_deprecated(tmp_path):
    from litkit.review import export_queue, import_judgments

    with pytest.warns(DeprecationWarning), pytest.raises(NotImplementedError):
        export_queue([])
    with pytest.warns(DeprecationWarning), pytest.raises(NotImplementedError):
        import_judgments(tmp_path / "q.csv")
