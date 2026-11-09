# LitKit

**LitKit is the group's shared toolkit for literature workflows.** It defines the standard
parts every literature pipeline needs: finding and preparing papers, classifying them,
extracting information with evidence, and normalizing what was extracted. It also defines
how their outputs are checked, reviewed by people, and evaluated.

> LitKit is a versioned contract-and-support library for literature workflows. It is not
> a workflow engine and not a knowledge-graph system.

---

## Why LitKit exists

The group has been running several literature pipelines in parallel, such as PRISMA-ARP,
`lit-screen` and its full-text branch, the lit-search skill, the SDoH extraction pipeline,
the normalization pipeline and OmniBioTwin KG, MedCausalAtlas. Each one re-implements
search, screening, extraction and review in its own way, with its own data formats, so
results can't be compared or reused.

LitKit fixes that by standardizing the parts the pipelines share:

- **One data format** for papers, documents, decisions, extracted values, groundings and
  human judgments, so outputs of one pipeline are readable by another.
- **One way to call each step**, so an implementation (a search source, an LLM strategy,
  an ontology service) can be swapped without touching the pipeline around it.
- **The same checks for everyone**, so every output is traceable: labels fit the task,
  values fit the form, and evidence points back to the exact sentences of the source text.
- **One human-review mechanism and one evaluation framework**, so approaches can be
  compared on the same annotated data and the best one chosen for everyone to use.

---

## How it fits: two layers

```
Pipelines: any workflow built on LitKit, each in its own repository with its own owner.
A pipeline chooses modules, orders the steps, and owns storage, UI and its process rules.
Examples (the group's current pipelines; more can be added):
  ┌──────────────────────────┬──────────────────────────────┬──────────────────────┬──────────────────────┬────────────┐
  │ Review pipeline          │ Information extraction       │ OmniBioTwin KG       │ MedCausalAtlas       │ ...        │
  │ (PRISMA-ARP)             │ (e.g. SDoH)                  │ (knowledge graph)    │ (knowledge graph)    │ any new    │
  │ uses modules 1 → 2 → 3   │ uses 3 (+ 1, 4 as needed)    │ uses 1 → 2 → 3 → 4   │ uses 1 → 3 → 4       │ workflow   │
  │                          │                              │ + graph              │ + graph              │            │
  └──────────────────────────┴──────────────────────────────┴──────────────────────┴──────────────────────┴────────────┘
                                         │ depend on a pinned LitKit version
LitKit: this repository
  ┌─────────────────┬─────────────────┬─────────────────┬──────────────────┐
  │ 1 Preparation   │ 2 Classification│ 3 Extraction    │ 4 Normalization  │   business modules
  ├─────────────────┴─────────────────┴─────────────────┴──────────────────┤
  │ schemas · documents & evidence · LLM access · provenance · search leads│   shared layer
  │ human review · evaluation                                              │   (cross-cutting)
  └────────────────────────────────────────────────────────────────────────┘
```

The group's current pipelines, as examples:

| Pipeline                           | Purpose                                  | Uses                                     |
| ---------------------------------- | ---------------------------------------- | ---------------------------------------- |
| Review pipeline (PRISMA-ARP)       | Run scoping / systematic reviews quickly | modules 1, 2, 3 + human review           |
| Information extraction (e.g. SDoH) | Extract study-specific data elements     | module 3, plus 1 and 4 as needed         |
| OmniBioTwin KG                     | Literature to knowledge graph            | modules 1–4, then graph construction     |
| MedCausalAtlas                     | Literature to knowledge graph            | modules 1, 3, 4, then graph construction |

---

## The four modules

Each module answers one question, is called through **entry points** (functions that
run a caller-supplied implementation and check its output), and is extended through
**interfaces** (Python `Protocol`s a team implements: a PubMed searcher, an LLM
classifier, an ontology normalizer, ...).

| Module               | Question it answers                                         | Entry points                    | Interfaces to implement                                                                               | Outputs                                       |
| -------------------- | ----------------------------------------------------------- | ------------------------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| **1 Preparation**    | Which papers, and what text can models read?                | `search`, `retrieve`, `parse`   | `Searcher`, `SearchImporter`, `QueryGenerator`, `ReferenceSource`, `Retriever`, `Parser`, `Annotator` | `SearchResult`, `RetrievalResult`, `Document` |
| **2 Classification** | Which label does a paper get?                               | `classify`                      | `Classifier`                                                                                          | `Classification`                              |
| **3 Extraction**     | Which data elements and findings does it report, and where? | `extract`, `extract_assertions` | `FormDesigner`, `FormExtractor`, `AssertionExtractor`, `Verifier`                                     | `ExtractionRecord`, `EvidenceAssertion`       |
| **4 Normalization**  | Which ontology / taxonomy concept is a mention?             | `normalize`                     | `Normalizer`                                                                                          | `Grounding`                                   |

### 1 Preparation: search, retrieval, parsing

- **Search.** A `Searcher` runs one query against one database and returns the papers
  plus a `SearchRun`: the exact query, date limits, filters, run time and hit count that
  PRISMA reporting needs. Searches run by hand in a database's own interface (Embase,
  Web of Science) are imported with a `SearchImporter`. `deduplicate` merges records of
  the same paper and reports which records were merged. `snowball` follows the
  references of included papers. Searchers and importers every pipeline needs are shared
  here, in `search.py` with `deduplicate` (PubMed, Europe PMC and arXiv searchers, RIS
  importer); all are stubs for now. A pipeline adds its own for other sources.
- **Retrieval.** A `Retriever` fetches the full text (and supplementary files) from one
  source. `retrieve_with_fallbacks` tries sources in order and keeps every attempt. A
  paper no source can provide becomes `needs_upload`, and a person uploads it
  (`register_upload`). The open-access retriever every pipeline needs is shared here
  (in `retrieval.py`: Europe PMC; a stub for now). Other sources are supplied by a pipeline;
  the default policy is open access only, and institutional-access sources are opt-in per
  pipeline.
- **Parsing.** A `Parser` turns the retrieved file into a `Document`: one canonical text
  with sections, paragraphs, sentences, table rows, citation markers and the bibliography,
  all as offsets into that text (see [Documents and evidence](#documents-and-evidence)).
  JATS XML and PDF parsers are shared here (in `parsing.py`; stubs for now).
- **Annotation** (optional). An `Annotator` adds sentences and entities to a `Document`,
  as input to extraction and normalization. A PubTator3 annotator is shared here (in
  `annotation.py`; a stub for now).

### 2 Classification: one framework for every labelling task

Title/abstract screening, full-text screening, study type, review type and any other
categorization are the same operation with a different `ClassificationTask`:

```python
ClassificationTask(
    task_id="fulltext-screening", input="fulltext",
    instructions="Research question, background, framework (PICOS, ...)",
    labels=["include", "exclude", "unsure"], abstain_label="unsure",
    criteria=[Criterion(id="I1", kind="inclusion", text="..."), Criterion(id="E1", kind="exclusion", text="...")],
    reasons_required_for=["exclude"],    # full-text exclusions must cite failed criteria
)
# study type: labels = design codes (e.g. SEVCO), multi_label=True, no criteria
```

A `Classification` holds the label(s), the criteria a paper fails, evidence spans and a
confidence. Multi-model strategies, such as two reviewers plus a judge, record each
decision they combined in `components`, so the whole audit trail is kept. A decision can
also be made from metadata alone (for example PubMed publication types), with
`document_id=None`.

### 3 Extraction: values and findings, each backed by evidence

- **Forms** (`ExtractionForm`) list the data elements a study needs: name, type (text,
  number, boolean, category, list), whether it is required, and its **cardinality**.
  `"one"` means at most one value per document. `"many"` means one record per independent
  occurrence, for example a hazard ratio at 6 months and another at 12 months. A form
  is drafted, edited and then confirmed; extraction only runs on a confirmed form.
- **Records** (`ExtractionRecord`) are either `reported` (a value plus the evidence it
  came from) or explicitly `not_reported`. A failed extraction is never a record; it is a
  step failure.
- **Findings** (`EvidenceAssertion`): subject, predicate, object, polarity (`negated`) and
  qualifiers (population, intervention, effect size and CI, ...), each with evidence.
  These feed claim matching and knowledge graphs downstream.

### 4 Normalization: grounding mentions

A `Normalizer` takes a `ConceptMention` (the wording and where it occurs) and returns a
`Grounding`: ranked candidate concepts and the selected one, or none if no candidate is
good enough. The selected concept must be one of the candidates. A concept chosen by a
rule or a person is first added as a candidate, with its `source` recorded. One
normalizer may search several vocabularies (`vocabularies`), for example UBERON, GO and
MONDO by mention type. An Ontology Lookup Service normalizer (`OLSNormalizer`) is shared
here (a stub for now).

---

## The shared layer

### Data contracts

All modules and pipelines exchange the types in `litkit.schemas` and nothing else:

```
SearchRun ─▶ Paper ─▶ RetrievalResult (main file + supplements) ─▶ Document
                                                                       │
        Classification (screening, study type, ...) ◀──────────────────┤
        ExtractionRecord / EvidenceAssertion (+ EvidenceSpan) ◀────────┤
        ConceptMention ─▶ Grounding (ranked candidates + selected) ◀───┘

HumanJudgment on any output ─▶ FinalClassification / FinalResult
SearchLead from any step ─▶ next round of search
```

### Documents and evidence

A `Document` is **one canonical text**. Sections, paragraphs, sentences, citation markers
and every evidence span are character offsets into it, checked when the document is built
(sentences lie inside their paragraph, citation markers inside the sentence they name,
references exist, ids are unique).

**LLMs never produce evidence positions; they produce quotes.** `evidence.locate(quote,
document, within=[sentence ids])` finds the quote in the text, ignoring case, whitespace
and PDF ligatures. It never matches across paragraphs. The result is an `EvidenceSpan`
holding the exact text and the ids of the sentences it covers. The caller then applies
one rule: no match means the quote is unsupported, one match means it is used, and several
matches means it is ambiguous (never take the first). `evidence.check` verifies a span
against its document, so "this value comes from sentences s3.p2.k1–k2" is a checked fact,
not a convention.

### Calling a module: `StepResult`

Every entry point works the same way: inputs, plus the task or form, plus the caller's
implementation, in; a `StepResult` out.

```python
result = classify(papers, task, MyClassifier(client), run_id="run-7", documents=docs)
result.outputs              # outputs that passed validation
result.failures             # per item, one or more: input not usable, implementation raised, or output invalid
                            #   (the rejected output is kept as JSON for debugging)
result.leads                # search leads the implementation returned
result.raise_for_failures() # only if you want to stop on the first problem
```

One bad item never stops the batch. Every output, every component of it and every lead
must carry the step's `run_id`. Each module has validators the entry points call, and
pipelines can call them directly:

| Module         | Validators                                                                                                     |
| -------------- | -------------------------------------------------------------------------------------------------------------- |
| Preparation    | `check_search_result`, `check_parse` (+ the `Document`'s own checks)                                           |
| Classification | `check` (task rules), `check_labels` (one rule for label sets), `check_evidence`                               |
| Extraction     | `check_record`, `check_records` (form, value types, cardinality, required fields, evidence), `check_assertion` |
| Normalization  | `check_grounding` (mention, document and paper, distinct candidates, selected ∈ candidates)                    |

### LLM access

LitKit implementations never call a specific provider. They receive an `LLMClient` when
they are constructed:

```python
response = client.complete(LLMRequest("screening.judge", messages, output=Verdict))
response.output                                   # parsed and validated Verdict
response.provenance(producer="dual+judge", run_id=run_id)
```

A pipeline plugs in its own LLM layer (Claude CLI, Codex, a cache, a budget) with a
few-line adapter. `OpenRouterClient` is the default: models are chosen by name from
`src/litkit/config/registry.yaml`, can differ per operation, and get retries, truncation
detection and structured output. `CostLedger` totals the cost each client reports per run,
whichever client it is.

### Provenance and extensions

Every generated record carries `Provenance`: producer, model and parameters, prompt
version, code revision, input hash, run id and the LitKit schema version.

Records that cross pipelines carry `extensions`, a dict keyed by pipeline name (for
example `{"ad-kg": {"certainty": "L2"}}`). A pipeline keeps its own fields there; LitKit
never reads them. A field moves into the contract once two pipelines need it.

### Search expansion

New keywords, concept synonyms, papers, cited references and database queries turn up
during every step, not only during search. Implementations return them with their output
as `SearchLead`s, and steps collect them in `StepResult.leads`. The pipeline decides which
leads a person accepts, then feeds accepted keywords to a `QueryGenerator` and accepted
papers back to classification. This makes the workflow iterative instead of a one-pass
chain.

### Human review

Human review is part of every module and serves three purposes: building development data,
producing gold labels for evaluation, and correcting outputs in real use.

1. **What needs a person.** `create_review_items(outputs, task, threshold)` returns a
   `ReviewItem` for each output that needs review: an abstain label, low or missing
   confidence, or an unresolved grounding. Items are references (target id, paper,
   document), not copies. The pipeline decides how to show them: a CSV, a worksheet or a
   web form.
2. **What people decided.** Each answer is a `HumanJudgment`: `accept`, `correct` (with a
   value), `reject`, or `abstain` (cannot decide, which escalates the item; it never
   counts as a rejection). It also records whether the reviewer saw the model's output, so
   model-induced bias can be measured.
3. **The final result.** The order of authority is adjudicator, then at least two
   agreeing reviewers, then the model (only when no review was required).
   `finalize_classification` returns a `FinalClassification`. `finalize` handles
   extraction records, assertions and groundings and returns a `FinalResult`, a decision
   record the pipeline applies to its own data. Agreement on values uses replaceable
   comparators (`litkit.compare`: normalized text, exact, or numeric tolerance;
   field-aware when needed).

### Evaluation

Evaluation **scores outputs from any source**: LitKit's own steps or a pipeline's
existing results. The scoring functions never run implementations; `evaluate_classifier` is
the one convenience that runs a classifier on a benchmark and scores each run.

| Module                         | Function                | Reports                                                                                                                             |
| ------------------------------ | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Classification                 | `score_classification`  | accuracy, kappa, sensitivity, P/R/F1 (multi-label), always with coverage and missing / spurious papers                              |
| Classification (run and score) | `evaluate_classifier`   | the same, per run, plus run consistency and cost per run                                                                            |
| Extraction                     | `score_extraction`      | P/R/F1 per field and overall (maximum one-to-one matching per paper, document and field), evidence match, missed / spurious records |
| Normalization                  | `score_normalization`   | accuracy, top-k candidate recall, resolved rate, always with coverage and missing / spurious mentions                               |
| Preparation                    | `summarize_preparation` | hits, records, duplicates removed, retrieval and parse rates                                                                        |

Gold data uses one common format, one directory per annotated study (`load_benchmark`
checks it and reports every problem at once). [`data/README.md`](data/README.md) gives
the format and the metric rules, and [`data/example/`](data/example/) is a complete
synthetic dataset to copy.

---

## Quick start

```bash
uv sync
cp .env.example .env        # then set OPENROUTER_API_KEY
```

A minimal screening classifier, run through LitKit, reviewed, and costed:

```python
from pydantic import BaseModel

from litkit import llm
from litkit.classification import classify
from litkit.evidence import locate
from litkit.llm import CostLedger, LLMRequest, OpenRouterClient
from litkit.review import create_review_items, finalize_classification
from litkit.schemas import (Classification, ClassificationTask, Criterion, Document, HumanJudgment,
                            Paper, Provenance)

task = ClassificationTask(
    task_id="abstract-screening", input="abstract",
    instructions="How are large language models used for causal inference on health data?",
    labels=["include", "exclude", "unsure"], abstain_label="unsure",
    criteria=[Criterion(id="I1", kind="inclusion", text="Uses a large language model."),
              Criterion(id="E1", kind="exclusion", text="Asks no causal question.")],
)


class Verdict(BaseModel):  # what the model returns: a label, a quote, a confidence
    label: str
    quote: str
    confidence: float


class OneCallClassifier:
    """One LLM call per paper; the model quotes, LitKit locates the quote."""

    strategy = "one-call"

    def __init__(self, client):
        self.client = client

    def classify(self, paper, document, task):
        prompt = f"{task.instructions}\nAnswer with one of {task.labels} and quote the sentence you rely on."
        r = self.client.complete(LLMRequest(
            "screening", [{"role": "system", "content": prompt}, {"role": "user", "content": document.text}], Verdict))
        spans = locate(r.output.quote, document)
        return Classification(
            paper_id=paper.paper_id, document_id=document.document_id, task_id=task.task_id,
            task_hash=task.hash(), labels=[r.output.label], confidence=r.output.confidence,
            evidence=spans if len(spans) == 1 else [],  # 0 = unsupported, >1 = ambiguous
            provenance=r.provenance(producer=self.strategy, run_id=llm.current_run_id()),
        )


papers = [Paper(paper_id="PMID:1", title="LLM-selected confounders for target trial emulation",
                abstract="We use a large language model to propose confounders for a target trial of statins.")]
docs = {p.paper_id: Document.from_abstract(p, Provenance(producer="search-record", run_id="run-1")) for p in papers}

ledger = CostLedger()
classifier = OneCallClassifier(ledger.wrap(OpenRouterClient("claude_haiku_4_5")))
result = classify(papers, task, classifier, run_id="run-1", documents=docs)

for item in create_review_items(result.outputs, task, threshold=0.8):  # e.g. low confidence
    # the pipeline shows item.target_id to a person, then records the answer:
    answer = HumanJudgment(reviewer="R1", purpose="correction", subject_kind=item.subject_kind,
                           paper_id=item.paper_id, subject_key=item.subject_key,
                           context_hash=item.context_hash, target_id=item.target_id,
                           action="accept", saw_model_output=True)
    decision = next(d for d in result.outputs if d.decision_id == item.target_id)
    final = finalize_classification(decision, [], answer, task, threshold=0.8, run_id="run-1")

print(result.failures, ledger.run("run-1").cost_usd)
```

### Using LitKit from a pipeline

1. Depend on a pinned LitKit version.
2. Write a thin adapter from the pipeline's records to LitKit's types. Pipeline-only fields
   go in `extensions["<pipeline>"]`.
3. Wrap the pipeline's own LLM layer as an `LLMClient`.
4. Call the entry points, render `ReviewItem`s in the pipeline's own UI, and score results
   with the evaluation functions.

`tests/conformance/` shows this for PRISMA-ARP and ad-kg on real samples of each
(`tests/fixtures/`): their screening decisions, extraction records, findings, study types
and groundings become valid LitKit records and pass LitKit's checks, review and scoring.
These adapters move into the pipelines when they adopt LitKit.

---

## Status

| Part                                                                                                 | State                                                |
| ---------------------------------------------------------------------------------------------------- | ---------------------------------------------------- |
| Data contracts (`schemas`), documents and evidence                                                   | done                                                 |
| Entry points and validators for all four modules                                                     | done                                                 |
| LLM client protocol, OpenRouter adapter, cost ledger, model registry + refresh tool                  | done                                                 |
| Human review: review items, judgments, final results for every output kind                           | done                                                 |
| Evaluation: benchmark format, metrics, scoring for all four modules                                  | done (preparation: counts only)                      |
| Conformance with PRISMA-ARP and ad-kg samples                                                        | done (adapters live in `tests/conformance/` for now) |
| Shared implementations (searchers, RIS importer, Europe PMC retriever, JATS / PDF parsers, `deduplicate`, PubTator annotator, OLS normalizer) | stubs (`NotImplementedError`); to be written       |
| **Reference implementations** (classifiers, extractors) | **not yet**: the module owners' next deliverable     |
| Real benchmark datasets from the group's annotated reviews                                           | not yet (`data/example/` is synthetic)               |

**Next, by module owner.** Each owner wraps the approaches the group already has behind
the module's interfaces, compares them with the module's evaluation on shared annotated
data, and recommends one default.

| Area                          | Owner |
| ----------------------------- | ----- |
| 1 Preparation                 | TBD   |
| 2 Classification              | TBD   |
| 3 Extraction                  | TBD   |
| 4 Normalization               | TBD   |
| Core (schemas, LLM, evidence) | TBD   |
| Evaluation                    | TBD   |
| Human review                  | TBD   |

Version 1.0 freezes the contracts once every module has at least one reference
implementation that runs on real annotated data. Until then (0.x), contracts may change.

---

## Repository layout

```
src/litkit/
├── schemas/            # data contracts, one file per module (common, preparation, classification,
│                       #   extraction, normalization, review)
├── evidence.py         # locate quotes -> EvidenceSpan with sentence ids; check spans
├── llm.py              # LLMClient protocol, OpenRouterClient, CostLedger, model registry access
├── results.py          # StepResult, Failure, WithLeads and the shared step runner
├── compare.py          # value comparators shared by review and evaluation
├── preparation/        # 1: search.py, retrieval.py, parsing.py, annotation.py (interfaces, entry points,
│                       #   and the shared implementations of each step)
├── classification/     # 2: Classifier, classify, check, check_labels, check_evidence
├── extraction/         # 3: extractors, extract, extract_assertions, check_record(s), check_assertion
├── normalization/      # 4: Normalizer, normalize, check_grounding; OLSNormalizer (shared stub)
├── review/             # review items, judgments, finalize, finalize_classification
├── evaluation/         # benchmark loader, metrics, one scoring file per module
└── config/             # model registry and providers
data/example/           # synthetic benchmark dataset in the common format
docs/                   # ARCHITECTURE, MODULES
tests/                  # unit tests, conformance adapters and real samples (fixtures/)
tools/refresh_models.py # refresh model prices and capabilities from OpenRouter
```

## Development

```bash
uv sync
cp .env.example .env    # then set OPENROUTER_API_KEY
uv run pytest
uv run ruff check .
```

Without uv, use pip with the pinned `requirements.txt` (same versions as `uv.lock`,
includes pytest and ruff, installs LitKit in editable mode):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`uv.lock` is the source of truth. After changing dependencies (`uv add ...`), regenerate
`requirements.txt` with `uv export --format requirements-txt --no-hashes --locked -o requirements.txt`
and commit both.

**Models.** Add a model by adding an entry to `src/litkit/config/registry.yaml`, then refresh
prices and capabilities with `uv run python tools/refresh_models.py`. A pipeline adds its own
models or providers in YAML files named by `LITKIT_REGISTRY` / `LITKIT_PROVIDERS` and refreshes
them with `uv run python tools/refresh_models.py <file>`. Every LLM call is logged without
prompts to `runs/llm_calls.jsonl` (`LITKIT_LLM_LOG`).

## Rules for contributors

- Modules exchange only the types in `litkit.schemas`. A schema change goes through a pull
  request reviewed by the core owner and the module owners it affects.
- Modules are pure: schema objects in, schema objects out; no file layout, workflow state or UI.
- LLMs return quotes; evidence spans come only from `evidence.locate`.
- Every generated record carries provenance.
- Retrieval defaults to open-access sources; institutional access is opt-in per pipeline.
- Never commit API keys, full-text PDFs or unpublished annotations (`data/benchmarks/` is git-ignored).
- Semantic versioning; pipelines pin a version.

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): the two layers, the placement rule and the cross-cutting concerns
- [`docs/MODULES.md`](docs/MODULES.md): every module's interfaces, status and owner
- [`data/README.md`](data/README.md): benchmark format and metric rules
- [`tests/fixtures/README.md`](tests/fixtures/README.md): sources and licences of the conformance samples
