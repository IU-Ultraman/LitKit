import pytest

from litkit.schemas import Classification, ClassificationTask, Criterion, Provenance


def prov(run_id: str = "r1") -> Provenance:
    return Provenance(producer="test", run_id=run_id)


@pytest.fixture
def screening_task() -> ClassificationTask:
    return ClassificationTask(
        task_id="fulltext-screening",
        input="fulltext",
        instructions="Do causal foundation models improve ...?",
        labels=["include", "exclude", "unsure"],
        criteria=[
            Criterion(id="I1", kind="inclusion", text="Uses a foundation model"),
            Criterion(id="E1", kind="exclusion", text="Not peer reviewed"),
        ],
        abstain_label="unsure",
        reasons_required_for=["exclude"],
    )


def decision(task: ClassificationTask, labels: str | list[str], paper_id: str = "p1", **kw) -> Classification:
    kw.setdefault("document_id", f"{paper_id}:doc")
    kw.setdefault("provenance", prov())
    return Classification(
        paper_id=paper_id,
        task_id=task.task_id,
        task_hash=task.hash(),
        labels=[labels] if isinstance(labels, str) else labels,
        **kw,
    )
