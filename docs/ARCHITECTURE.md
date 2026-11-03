# Architecture

## Two layers

**Pipelines** deliver results for a purpose and have an owner each, for example:

| Pipeline                           | Purpose                                           | Uses                                            |
| ---------------------------------- | ------------------------------------------------- | ----------------------------------------------- |
| Review pipeline (PRISMA-ARP)       | Run scoping / systematic reviews quickly          | 1, 2, 3 + human review                          |
| Information extraction (e.g. SDoH) | Extract study-specific data elements for research | 3 (+ 1, 4 as needed)                            |
| OmniBioTwin KG                     | Literature to knowledge graph                     | 1, 2, 3, 4 + graph construction, claim matching |
| MedCausalAtlas                     | Literature to knowledge graph                     | 1, 3, 4 + graph construction                    |

**Shared modules** (this repo) are the parts two or more pipelines need:

| Module                              | Scope                                                                                                                                                                                                           |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1 Literature search and preparation | Search, import of manual searches, deduplication, snowballing; retrieval of full texts, supplementary files and linked resources; parsing into Documents LLMs / VLMs can read; annotation (sentences, entities) |
| 2 Classification                    | Title/abstract screening, full-text screening, study type, other categorization: one interface, task-specific labels and criteria                                                                               |
| 3 Information extraction            | Extraction forms (design, fill), findings as assertions, verification; every value backed by located evidence                                                                                                   |
| 4 Normalization                     | Mapping mentions to ontology concepts or existing taxonomies                                                                                                                                                    |
| Shared layer                        | Schemas, LLM client, evidence locating, human review, evaluation                                                                                                                                                |

## What goes where

Used by two or more pipelines -> shared module. Used by one -> that pipeline.

| Item                                                                            | Where            | Why                                                         |
| ------------------------------------------------------------------------------- | ---------------- | ----------------------------------------------------------- |
| Search, retrieval, parsing, classification, extraction, normalization           | shared           | several pipelines                                           |
| Human review records, review items (what needs a person), finalizing decisions  | shared           | all pipelines                                               |
| Rendering review queues (CSV, worksheet, web UI), reviewer assignment, blinding | each pipeline    | differ per pipeline                                         |
| Agreement metrics, benchmark format                                             | shared           | all pipelines                                               |
| Kappa calibration gates (e.g. kappa >= 0.8 before the full run)                 | review pipeline  | its own process rule                                        |
| Graph construction, claim matching                                              | each KG pipeline | only KG pipelines use them; specific to each graph's schema |
| Orchestration, storage layout, UI, agent runners                                | each pipeline    | differ per pipeline                                         |

## Calling a module

Every step: inputs + task / form + an injected implementation (searcher, retriever,
parser, classifier, extractor, normalizer; built with the caller's LLMClient or ontology
service) -> `StepResult` with validated outputs, per-item failures and search leads. A
step validates what the implementation returns (labels against the task, values against
the form, evidence against the document, groundings against their candidates, run_id on
everything); it never orders steps. That stays in the pipeline.

## Cross-cutting concerns

**Human review** (`litkit.review`, `schemas/review.py`). One record type, `HumanJudgment`,
for a person's judgment on any output (classification, extraction, grounding, assertion)
and for any purpose: building development data (`annotation`), gold for evaluation
(`evaluation`), and checking outputs in real use (`correction`). Gold datasets and
production review use the same records. `create_review_items` queues outputs that need a
person (as references; the pipeline renders them). `finalize_classification` turns a model
decision plus judgments into the `FinalClassification` downstream steps consume;
`finalize` does the same for extraction records, assertions and groundings and returns a
`FinalResult`, a decision record the caller applies to its own data. Precedence:
adjudicator > two or more agreeing reviewers > model (only when review was not required).
An abstention leaves the output pending; it is never read as a rejection. When applying a
grounding result whose concept no tool proposed (source "human"), add it to the
grounding's candidates before selecting it.

**Evaluation** (`litkit.evaluation`). Shared: dataset format and loader, gold rule,
metrics, a run harness that tags LLM calls with a run id, and a `CostLedger` that totals the
cost each run's LLM responses report, whichever client made them.
Per module: how a prediction is matched to gold and which metrics count. Because every
implementation of a module has the same interface, the group's existing approaches run
on the same benchmark and can be compared directly.

**Search expansion** (`SearchLead`). Keywords, synonyms, papers, references and queries
are found during search (snowballing), classification, extraction, normalization and
human review. Implementations return them with their output (`WithLeads`), steps collect
them in `StepResult.leads`; a person accepts or rejects them; the pipeline feeds accepted
keywords and synonyms to a `QueryGenerator` and accepted papers and references to
classification as new candidates.

## Data chain

```
SearchRun -> Paper -> RetrievalResult (main + supplementary Artifacts) -> Document (text; section > paragraph > sentence offsets; citations -> references)
                                                                              │
          Classification (task: screening, study type, ...) ◀─────────────────┤
          ExtractionRecord / EvidenceAssertion (+ EvidenceSpan) ◀─────────────┤
          ConceptMention -> Grounding (candidates + selected) ◀───────────────┘
HumanJudgment on any of these -> FinalClassification (classification) / FinalResult (extraction, assertion, grounding)
SearchLead from any step -> search expansion
```
