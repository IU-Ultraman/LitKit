"""Evaluation of module 2.

score_classification scores decisions from any source (a `classify` StepResult or a
pipeline's own results) against gold labels. evaluate_classifier runs a Classifier on a
benchmark task several times and scores each run, adding run consistency and cost.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from uuid import uuid4

from pydantic import BaseModel

from litkit import llm
from litkit.classification import Classifier, check, check_labels, labels_of
from litkit.evaluation.benchmark import Benchmark
from litkit.evaluation.metrics import PRF, cohen_kappa, prf_sets, run_consistency, sensitivity
from litkit.schemas import Classification, ClassificationTask, Document, Provenance


class ClassificationReport(BaseModel):
    benchmark: str
    task_id: str
    strategy: str
    n_papers: int  # papers scored: gold label and, for full-text tasks, a document
    n_without_gold: int  # judged papers left out: reviewers disagree or only abstain
    n_without_document: int  # full-text tasks: gold-labelled papers with no document
    run_ids: list[str]
    # Single-label tasks: kappa and sensitivity. Multi-label tasks: micro P/R/F1 over
    # (paper, label) pairs. Each list has one entry per run; None when not applicable.
    kappa: list[float] | None
    sensitivity: list[float] | None  # None if multi-label or no "positive" label
    prf: list[PRF] | None
    consistency: float | None  # same label set in every run; None for a single run
    # Per run, from the CostLedger the classifier's client was wrapped with; None when no
    # ledger was given (cost unknown, not zero). Check RunCost.complete before comparing.
    cost: list[llm.RunCost] | None
    runs: list[list[Classification]]  # per run, in paper_id order; for error analysis
    provenance: Provenance  # input_hash = Benchmark.hash(); run_id = the evaluation's id


def evaluate_classifier(
    classifier: Classifier,
    benchmark: Benchmark,
    task_id: str,
    n_runs: int = 3,
    positive: str = "include",
    lost: str = "exclude",
    code_revision: str | None = None,
    ledger: llm.CostLedger | None = None,
) -> ClassificationReport:
    """Classify every gold-labelled paper n_runs times and score the runs against gold.

    Each run has its own run_id; LLM calls inside a run are tagged with it, so cost is
    per run. Every decision is checked against the task (classification.check).
    positive / lost: labels for sensitivity (screening: include / exclude).
    ledger: the CostLedger the classifier's LLMClient is wrapped with (ledger.wrap), for
    cost per run with any client; without it the report's cost is None.
    Metadata-only decisions (document_id None) are allowed: the classifier gets the
    document but may decide without it.
    """
    if n_runs < 1:
        raise ValueError(f"n_runs must be at least 1, got {n_runs}")
    task = benchmark.tasks[task_id]
    abstain = {task.abstain_label} - {None}
    gold = benchmark.gold("classification", task_id, exclude=abstain)
    judged = {
        j.paper_id
        for j in benchmark.judgments
        if j.subject_kind == "classification" and j.subject_key == task_id
    }
    paper_ids = sorted(p for p in gold if task.input == "abstract" or p in benchmark.documents)
    if not paper_ids:
        raise ValueError(f"benchmark {benchmark.name!r} has no gold-labelled papers for {task_id}")

    evaluation_id = f"eval-{benchmark.name}-{task_id}-{classifier.strategy}-{uuid4().hex[:8]}"
    run_ids, runs = [], []
    for r in range(1, n_runs + 1):
        run_id = f"{evaluation_id}-{r}"
        decisions = []
        with llm.run_context(run_id):
            for paper_id in paper_ids:
                paper = benchmark.papers[paper_id]
                document = (
                    Document.from_abstract(paper, Provenance(producer="search-record", run_id=run_id))
                    if task.input == "abstract"
                    else benchmark.documents[paper_id]
                )
                d = classifier.classify(paper, document, task)
                if d.paper_id != paper_id:
                    raise ValueError(f"classifier returned a decision for {d.paper_id}, not {paper_id}")
                check(d, task)
                decisions.append(d)
        run_ids.append(run_id)
        runs.append(decisions)

    gold_sets = [tuple(gold[p]) for p in paper_ids]  # sorted label lists (Benchmark.gold)
    pred_sets = [[tuple(sorted(d.labels)) for d in run] for run in runs]
    single = not task.multi_label
    raw = [[labels[0] for labels in run] for run in pred_sets] if single else None
    gold_list = [labels[0] for labels in gold_sets] if single else None
    return ClassificationReport(
        benchmark=benchmark.name,
        task_id=task_id,
        strategy=classifier.strategy,
        n_papers=len(paper_ids),
        n_without_gold=len(judged - gold.keys()),
        n_without_document=len(gold) - len(paper_ids),
        run_ids=run_ids,
        kappa=[cohen_kappa(run, gold_list) for run in raw] if single else None,
        sensitivity=[sensitivity(run, gold_list, positive, lost) for run in raw]
        if single and positive in task.labels
        else None,
        prf=None
        if single
        else [
            prf_sets(
                ((p, x) for p, labels in zip(paper_ids, run, strict=True) for x in labels),
                ((p, x) for p, labels in zip(paper_ids, gold_sets, strict=True) for x in labels),
            )
            for run in pred_sets
        ],
        consistency=run_consistency([[" ".join(labels) for labels in run] for run in pred_sets])
        if n_runs > 1
        else None,
        cost=[ledger.run(run_id) for run_id in run_ids] if ledger else None,
        runs=runs,
        provenance=Provenance(
            producer="evaluation.evaluate_classifier",
            code_revision=code_revision,
            input_hash=benchmark.hash(),
            run_id=evaluation_id,
        ),
    )


class ClassificationScore(BaseModel):
    task_id: str
    n_gold: int
    n_aligned: int  # gold papers with a decision
    coverage: float  # n_aligned / n_gold; read the scores together with it
    accuracy: float  # on aligned papers: the decision's label set equals the gold one
    # Single-label tasks: kappa over the raw labels (the abstain label is its own category)
    # and sensitivity (positive / lost labels). Multi-label tasks: micro P/R/F1 over
    # (paper, label) pairs. None when not applicable.
    kappa: float | None
    sensitivity: float | None
    prf: PRF | None
    errors: list[str]  # aligned paper_ids whose labels differ from gold
    missing: list[str]  # gold paper_ids without a decision
    spurious: list[str]  # decided paper_ids without gold
    provenance: Provenance


def score_classification(
    predicted: list[Classification],
    gold: Mapping[str, str | list[str]],
    task: ClassificationTask,
    *,
    run_id: str,
    positive: str = "include",
    lost: str = "exclude",
) -> ClassificationScore:
    """Score decisions against gold labels (paper_id -> label, or list of labels for a
    multi-label task), e.g. Benchmark.gold(...) or a dict read from a spreadsheet.
    Decisions must fit the task (classification.check: same task and version, valid
    labels); gold labels follow the same label-set rule. Raises ValueError otherwise,
    or for two decisions on one paper."""
    by_paper = {c.paper_id: c for c in predicted}
    if len(by_paper) != len(predicted):
        raise ValueError("more than one decision for a paper")
    for c in predicted:
        check(c, task)
    gold_sets = {}
    for paper_id, value in gold.items():
        labels = labels_of(value)
        try:
            check_labels(labels, task)
        except ValueError as e:
            raise ValueError(f"gold for {paper_id}: {e}") from None
        gold_sets[paper_id] = tuple(sorted(labels))
    aligned = sorted(by_paper.keys() & gold_sets.keys())
    pred_sets = {p: tuple(sorted(by_paper[p].labels)) for p in aligned}
    errors = [p for p in aligned if pred_sets[p] != gold_sets[p]]
    single = not task.multi_label and bool(aligned)
    pred_list = [pred_sets[p][0] for p in aligned] if single else []
    gold_list = [gold_sets[p][0] for p in aligned] if single else []

    def share(x: int, total: int) -> float:
        return x / total if total else math.nan

    return ClassificationScore(
        task_id=task.task_id,
        n_gold=len(gold_sets),
        n_aligned=len(aligned),
        coverage=share(len(aligned), len(gold_sets)),
        accuracy=share(len(aligned) - len(errors), len(aligned)),
        kappa=cohen_kappa(pred_list, gold_list) if single else None,
        sensitivity=sensitivity(pred_list, gold_list, positive, lost) if single and positive in task.labels else None,
        prf=prf_sets(((p, x) for p in aligned for x in pred_sets[p]), ((p, x) for p in aligned for x in gold_sets[p]))
        if task.multi_label
        else None,
        errors=errors,
        missing=sorted(gold_sets.keys() - by_paper.keys()),
        spurious=sorted(by_paper.keys() - gold_sets.keys()),
        provenance=Provenance(producer="evaluation.score_classification", run_id=run_id),
    )
