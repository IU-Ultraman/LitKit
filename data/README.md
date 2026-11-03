# Benchmark datasets

One dataset = one annotated study (e.g. a review), converted to this format. It holds
whatever the study has, so one dataset can evaluate several modules;
`Benchmark.supports()` lists which. Datasets go in `data/benchmarks/<name>/` (git-ignored).

`data/example/` is a small synthetic dataset in this format that every module's evaluation
can use (`load_benchmark("example", Path("data"))`); copy its layout when converting a study.

```
data/benchmarks/<name>/
├── papers.jsonl             # Paper, one per line (required)
├── tasks.json               # list of ClassificationTask             -> classification
├── judgments.jsonl          # HumanJudgment: gold labels             -> classification
├── extraction_form.json     # ExtractionForm                         -> extraction
├── extraction_gold.jsonl    # ExtractionRecord: gold records         -> extraction
├── documents.jsonl          # Document, kind "fulltext", one per paper
├── search.jsonl             # SearchRun                              -> preparation
└── normalization_gold.jsonl # NormalizationLabel                     -> normalization
```

`load_benchmark(name)` checks everything and reports all problems in one error: invalid
lines (file and line number), then cross-file problems (unknown papers, tasks or fields,
labels outside the task, judgments made under another task version, spans that do not
match the document).

## Conventions

- Classification gold labels are `HumanJudgment`s with `purpose: "evaluation"` (or
  `"annotation"`), no `target_id`. One line per reviewer per paper and task:
  `subject_key` = task_id, `context_hash` = that task's `hash()`, `value` = label, or a
  list of labels for a multi-label task (order does not matter).
- Extraction gold is `extraction_gold.jsonl`, one `ExtractionRecord` per occurrence (several for a
  `cardinality: "many"` field), with `status`, `occurrence` and `evidence` when the study recorded
  them; form id and version as in `extraction_form.json`.
- `normalization_gold.jsonl`: each label has the `mention_id` of the mention it grades.
- An adjudicated or consensus value is reviewer `"final"`.
- `failed_criteria`: criterion ids that make the paper ineligible; give them whenever the
  study recorded reasons.
- `saw_model_output`: true if the reviewer saw a model output before deciding.
- `search.jsonl`: `run_at` is when the search originally ran.
- `normalization_gold.jsonl`: `span` when the document is in `documents.jsonl`, otherwise
  `context` (the sentence with the mention). `concepts` lists every acceptable answer.

## Shared metric rules

- **Gold** per paper and subject: reviewer `"final"` if present, otherwise the value all
  reviewers agree on. Disagreements, and agreement on the task's abstain label, have no
  gold; they are left out and counted.
- **Cohen's kappa** over raw labels; the abstain label is its own category. NaN when both
  raters use one and the same label (open decision, see docs/MODULES.md).
- **Sensitivity** (screening): share of gold `include` the classifier did not `exclude`.
- **Multi-label tasks**: micro precision / recall / F1 over (paper, label) pairs instead of kappa.
- **Precision / recall / F1** (`prf`, `prf_sets`): NaN when a denominator is zero.
- **Run consistency**: share of items with the same output in every repeated run.
- **Cost**: per run, from the `llm.CostLedger` the classifier's client is wrapped with (works with any
  LLMClient); reports without a ledger give cost `None` (unknown), never 0. A `RunCost` counts
  cached and unpriced calls, so an incomplete total is visible.
- **Extraction** (`score_extraction`): records grouped by paper, document, form, version and field;
  reported gold and predicted values paired one to one by maximum matching (`compare`, default
  `normalized_compare`, or a record-level `match`). Unmatched predictions are FP, unmatched gold FN;
  both "not reported" is correct and not counted. Evidence match: of matched pairs with gold
  evidence, the share whose predicted evidence overlaps it.
- **Normalization** (`score_normalization`): aligned by mention_id; accuracy and resolved rate on
  aligned mentions, always with coverage and the missing / spurious ids; top-k candidate recall
  over candidates in their ranked order, only for mentions whose gold lists a concept.
- **Preparation** (`summarize_preparation`): counts and rates only (hits, records, duplicates
  removed, retrieval statuses and rate, parse rate excluding inputs the parser could not take).
- Module-specific matching and metrics are defined in `litkit/evaluation/<module>.py`.
