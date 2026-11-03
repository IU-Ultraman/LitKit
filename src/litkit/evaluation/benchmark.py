"""Benchmark datasets in the common format (data/README.md).

One dataset is one annotated study (e.g. a review). It holds what that study has, so the
same dataset can evaluate several modules; `Benchmark.supports()` says which.
Classification gold labels are HumanJudgments, the same records human review produces in
real use. Extraction gold is ExtractionRecords (several occurrences per field, status,
evidence). Normalization gold is NormalizationLabels, aligned by mention_id.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from litkit import evidence
from litkit.classification import check_labels, labels_of
from litkit.schemas import (
    ClassificationTask,
    Document,
    ExtractionForm,
    ExtractionRecord,
    HumanJudgment,
    NormalizationLabel,
    Paper,
    SearchRun,
    SubjectKind,
)

M = TypeVar("M", bound=BaseModel)
MODULES = ("preparation", "classification", "extraction", "normalization")


class Benchmark(BaseModel):
    """One annotated study. Optional parts are empty when the dataset lacks them."""

    name: str
    papers: dict[str, Paper]
    tasks: dict[str, ClassificationTask] = {}
    judgments: list[HumanJudgment] = []
    documents: dict[str, Document] = {}  # parsed full texts, by paper_id
    search_runs: list[SearchRun] = []
    extraction_form: ExtractionForm | None = None
    extraction_gold: list[ExtractionRecord] = []
    normalization_gold: list[NormalizationLabel] = []

    def hash(self) -> str:
        """Version of the dataset contents; recorded in evaluation reports."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]

    def supports(self) -> list[str]:
        """Modules this dataset can evaluate."""
        kinds = {j.subject_kind for j in self.judgments}
        has = {
            "preparation": bool(self.search_runs or self.documents),
            "classification": bool(self.tasks) and "classification" in kinds,
            "extraction": self.extraction_form is not None and bool(self.extraction_gold),
            "normalization": bool(self.normalization_gold),
        }
        return [m for m in MODULES if has[m]]

    def gold(self, kind: SubjectKind, subject_key: str, exclude: set[Any] = frozenset()) -> dict[str, Any]:
        """Gold value per paper_id for one subject (a task_id or a form field).

        Reviewer "final" if present, otherwise the value all reviewers agree on.
        Classification values are returned as a sorted list of labels. Papers
        whose reviewers disagree, or whose agreed value is in `exclude` (e.g. the task's
        abstain label), have no gold value and are left out.
        """
        by_paper: dict[str, list[HumanJudgment]] = defaultdict(list)
        for j in self.judgments:
            if j.subject_kind == kind and j.subject_key == subject_key:
                by_paper[j.paper_id].append(j)
        gold = {}
        for paper_id, js in by_paper.items():
            final = [j for j in js if j.reviewer == "final"]
            values = {json.dumps(_canonical(kind, j.value), sort_keys=True) for j in final or js}
            if len(values) != 1:
                continue
            value = json.loads(values.pop())
            excluded = bool(set(value) & set(exclude)) if kind == "classification" and value else value in exclude
            if not excluded:
                gold[paper_id] = value
        return gold


def _canonical(kind: SubjectKind, value: Any) -> Any:
    """Classification labels as a sorted list, so ["a", "b"], ["b", "a"] and (single) "a" / ["a"] compare equal."""
    if kind == "classification" and value is not None:
        return sorted({value} if isinstance(value, str) else set(value))
    return value


def _describe(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, err['loc'])) or 'record'}: {err['msg']}" for err in e.errors())


def _jsonl(path: Path, model: type[M], problems: list[str]) -> list[M]:
    """The valid records of a JSONL file; each invalid line is added to problems."""
    if not path.exists():
        return []
    records = []
    for i, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(model.model_validate_json(line))
        except ValidationError as e:
            problems.append(f"{path.name}:{i}: {_describe(e)}")
    return records


def _json(path: Path, adapter: TypeAdapter, problems: list[str]) -> Any:
    if not path.exists():
        return None
    try:
        return adapter.validate_json(path.read_text())
    except ValidationError as e:
        problems.append(f"{path.name}: {_describe(e)}")
        return None


def load_benchmark(name: str, root: Path = Path("data/benchmarks")) -> Benchmark:
    """Load and check one dataset directory. Raises ValueError listing every problem
    found: invalid lines (file and line number), then cross-file checks on the lines
    that loaded."""
    d = root / name
    if not (d / "papers.jsonl").exists():
        raise ValueError(f"benchmark {name!r}: {d / 'papers.jsonl'} is missing")
    problems: list[str] = []
    papers = _jsonl(d / "papers.jsonl", Paper, problems)
    tasks = _json(d / "tasks.json", TypeAdapter(list[ClassificationTask]), problems) or []
    form = _json(d / "extraction_form.json", TypeAdapter(ExtractionForm), problems)
    judgments = _jsonl(d / "judgments.jsonl", HumanJudgment, problems)
    documents = _jsonl(d / "documents.jsonl", Document, problems)
    search_runs = _jsonl(d / "search.jsonl", SearchRun, problems)
    extraction_gold = _jsonl(d / "extraction_gold.jsonl", ExtractionRecord, problems)
    normalization_gold = _jsonl(d / "normalization_gold.jsonl", NormalizationLabel, problems)

    bench = Benchmark(
        name=name,
        papers={p.paper_id: p for p in papers},
        tasks={t.task_id: t for t in tasks},
        judgments=judgments,
        documents={doc.paper_id: doc for doc in documents},
        search_runs=search_runs,
        extraction_form=form,
        extraction_gold=extraction_gold,
        normalization_gold=normalization_gold,
    )
    if len(bench.papers) != len(papers):
        problems.append("papers.jsonl: duplicate paper_id")
    if len(bench.tasks) != len(tasks):
        problems.append("tasks.json: duplicate task_id")
    if len(bench.documents) != len(documents):
        problems.append("documents.jsonl: more than one document for a paper")
    problems += [f"documents.jsonl: {doc.document_id} is not a full text" for doc in documents if doc.kind != "fulltext"]

    fields = {f.name for f in form.fields} if form else set()
    for j in judgments:
        where = f"judgments.jsonl: {j.paper_id} {j.subject_key} ({j.reviewer})"
        if j.subject_kind == "classification":
            task = bench.tasks.get(j.subject_key)
            if task is None:
                problems.append(f"{where}: no task {j.subject_key!r} in tasks.json")
                continue
            if j.context_hash != task.hash():
                problems.append(f"{where}: context_hash {j.context_hash} != task hash {task.hash()}")
            try:
                check_labels(labels_of(j.value), task)
            except ValueError as e:
                problems.append(f"{where}: {e}")
            if unknown := task.unknown_criteria(j.failed_criteria):
                problems.append(f"{where}: unknown criteria {unknown}")
        elif j.subject_kind == "extraction" and j.subject_key not in fields:
            problems.append(f"{where}: field {j.subject_key!r} is not in extraction_form.json")

    referenced = [
        *(("documents.jsonl", doc.paper_id) for doc in documents),
        *(("judgments.jsonl", j.paper_id) for j in judgments),
        *(("extraction_gold.jsonl", r.paper_id) for r in extraction_gold),
        *(("normalization_gold.jsonl", n.paper_id) for n in normalization_gold),
    ]
    problems += [f"{file}: unknown paper_id {pid}" for file, pid in referenced if pid not in bench.papers]

    docs_by_id = {doc.document_id: doc for doc in documents}
    if extraction_gold and form is None:
        problems.append("extraction_gold.jsonl: no extraction_form.json to check it against")
    ids = [r.record_id for r in extraction_gold]
    if len(set(ids)) != len(ids):
        problems.append("extraction_gold.jsonl: duplicate record_id")
    for r in extraction_gold if form else []:
        where = f"extraction_gold.jsonl: {r.record_id}"
        if (r.form_id, r.form_version) != (form.form_id, form.version):
            problems.append(f"{where}: form {r.form_id} v{r.form_version}, not {form.form_id} v{form.version}")
        if r.field not in fields:
            problems.append(f"{where}: field {r.field!r} is not in extraction_form.json")
        doc = docs_by_id.get(r.document_id)
        for span in r.evidence if doc else []:
            try:
                evidence.check(span, doc)
            except ValueError as e:
                problems.append(f"{where}: {e}")
    mention_ids = [n.mention_id for n in normalization_gold]
    if len(set(mention_ids)) != len(mention_ids):
        problems.append("normalization_gold.jsonl: duplicate mention_id")
    for n in normalization_gold:
        if n.span is None:
            continue
        where = f"normalization_gold.jsonl: {n.paper_id} {n.mention!r}"
        doc = docs_by_id.get(n.span.document_id)
        if doc is None or doc.paper_id != n.paper_id:
            problems.append(f"{where}: span is in {n.span.document_id}, not a document of this paper")
            continue
        try:
            evidence.check(n.span, doc)
        except ValueError as e:
            problems.append(f"{where}: {e}")
    if problems:
        raise ValueError(f"benchmark {name!r}:\n" + "\n".join(problems))
    return bench
