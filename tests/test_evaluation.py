import json
import math

import pytest
from conftest import decision
from pydantic import BaseModel

from litkit.evaluation import aligned, cohen_kappa, evaluate_classifier, load_benchmark, sensitivity
from litkit.schemas import HumanJudgment, Paper


def test_metrics():
    assert cohen_kappa(["include", "exclude"], ["include", "exclude"]) == 1.0
    assert math.isnan(cohen_kappa(["exclude"] * 3, ["exclude"] * 3))
    assert sensitivity(["unsure", "exclude"], ["include", "include"]) == 0.5
    assert aligned({"a": 1, "b": 2}, {"b": 3, "c": 4}) == (["b"], [2], [3])


def _write(d, name, rows):
    (d / name).write_text("\n".join(r.model_dump_json() for r in rows) + "\n")


@pytest.fixture
def bench_dir(tmp_path, screening_task):
    task = screening_task.model_copy(update={"task_id": "abstract-screening", "input": "abstract"})
    d = tmp_path / "toy"
    d.mkdir()
    _write(d, "papers.jsonl", [Paper(paper_id=p, title=f"Paper {p}") for p in ("p1", "p2", "p3")])
    (d / "tasks.json").write_text(json.dumps([task.model_dump(mode="json")]))

    def label(paper_id, reviewer, value):
        return HumanJudgment(
            reviewer=reviewer, purpose="evaluation", subject_kind="classification", paper_id=paper_id,
            subject_key=task.task_id, context_hash=task.hash(), value=value, saw_model_output=False,
        )

    _write(d, "judgments.jsonl", [
        label("p1", "R1", "include"), label("p1", "R2", "include"),
        label("p2", "R1", "include"), label("p2", "R2", "exclude"), label("p2", "final", "exclude"),
        label("p3", "R1", "include"), label("p3", "R2", "exclude"),  # disagreement: no gold
    ])
    return tmp_path, task


def test_load_benchmark_gold_and_supports(bench_dir):
    root, task = bench_dir
    b = load_benchmark("toy", root)
    assert b.gold("classification", task.task_id) == {"p1": ["include"], "p2": ["exclude"]}
    assert b.supports() == ["classification"]


def test_load_benchmark_reports_problems(bench_dir):
    root, _ = bench_dir
    with (root / "toy" / "judgments.jsonl").open("a") as f:
        f.write(json.dumps({"reviewer": "R1"}) + "\n")
    with pytest.raises(ValueError, match=r"judgments.jsonl:8"):
        load_benchmark("toy", root)


def test_evaluate_classifier(bench_dir, monkeypatch):
    root, task = bench_dir
    monkeypatch.setenv("LITKIT_LLM_LOG", str(root / "calls.jsonl"))

    class AlwaysInclude:
        strategy = "always-include"

        def classify(self, paper, document, task):
            assert document.kind == "abstract"
            return decision(task, "include", paper_id=paper.paper_id)

    report = evaluate_classifier(AlwaysInclude(), load_benchmark("toy", root), task.task_id, n_runs=2)
    assert (report.n_papers, report.n_without_gold) == (2, 1)
    assert report.sensitivity == [1.0, 1.0]
    assert report.consistency == 1.0
    assert report.cost is None  # no ledger given: unknown, not zero


def test_prf():
    from litkit.evaluation import prf, prf_sets

    r = prf_sets({("p1", "a"), ("p1", "b"), ("p2", "a")}, {("p1", "a"), ("p2", "b")})
    assert (r.tp, r.fp, r.fn) == (1, 2, 1)
    assert (r.precision, r.recall) == (1 / 3, 1 / 2)
    assert r.f1 == 2 / 5
    assert math.isnan(prf(0, 0, 0).precision)


def test_evaluate_multi_label_classifier(tmp_path, monkeypatch):
    from litkit.schemas import ClassificationTask

    monkeypatch.setenv("LITKIT_LLM_LOG", str(tmp_path / "calls.jsonl"))
    task = ClassificationTask(task_id="study-type", input="abstract", instructions="",
                              labels=["sr", "ma", "cohort"], multi_label=True)
    d = tmp_path / "st"
    d.mkdir()
    _write(d, "papers.jsonl", [Paper(paper_id=p, title=p) for p in ("p1", "p2")])
    (d / "tasks.json").write_text(json.dumps([task.model_dump(mode="json")]))
    _write(d, "judgments.jsonl", [
        HumanJudgment(reviewer="final", purpose="evaluation", subject_kind="classification", paper_id=p,
                      subject_key="study-type", context_hash=task.hash(), value=v, saw_model_output=False)
        for p, v in (("p1", ["ma", "sr"]), ("p2", "cohort"))
    ])

    class FromMetadata:
        strategy = "pubmed-publication-types"

        def classify(self, paper, document, task):
            return decision(task, ["sr"], paper_id=paper.paper_id, document_id=None)

    report = evaluate_classifier(FromMetadata(), load_benchmark("st", tmp_path), "study-type", n_runs=1)
    assert report.kappa is None and report.sensitivity is None
    [r] = report.prf
    assert (r.tp, r.fp, r.fn) == (1, 1, 2)  # p1: sr found, ma missed; p2: sr spurious, cohort missed


def test_evaluation_cost_comes_from_the_ledger(bench_dir):
    from litkit.llm import CostLedger, LLMRequest, LLMResponse

    root, task = bench_dir

    class Out(BaseModel):
        label: str

    class Client:
        def complete(self, request):
            return LLMResponse(Out(label="include"), cost_usd=0.01)

    class LLMClassifier:
        strategy = "one-call"

        def __init__(self, client):
            self.client = client

        def classify(self, paper, document, task):
            r = self.client.complete(LLMRequest("screening", [{"role": "user", "content": paper.title}], Out))
            return decision(task, r.output.label, paper_id=paper.paper_id)

    ledger = CostLedger()
    report = evaluate_classifier(LLMClassifier(ledger.wrap(Client())), load_benchmark("toy", root), task.task_id,
                                 n_runs=2, ledger=ledger)
    assert [(c.calls, round(c.cost_usd, 6)) for c in report.cost] == [(2, 0.02), (2, 0.02)]
