# Modules

Each owner's first deliverable: wrap the approaches the group already has behind the
module interface, build or convert a benchmark, compare them with the module's evaluation
function, and recommend one default.

Status: **done** = implemented and tested; **interface** = Protocol only; **stub** = planned function, raises NotImplementedError;
**shared stub(s)** = implementations every pipeline uses, in the step's file, raising NotImplementedError until written.

## 1 Literature search and preparation — owner: TBD

| Part                                  | Interface / function                                                                                                                                    | Status                |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| Search                                | `Searcher.search(query, max_results, date_from, date_to, filters) -> SearchResult`; step `search` + `check_search_result`; shared `PubMedSearcher`, `EuropePMCSearcher`, `ArxivSearcher` | interface; step done; shared stubs |
| Manual searches (Embase, WoS exports) | `SearchImporter.load(...) -> SearchResult`; shared `RisImporter` | interface; shared stub |
| Query generation                      | `QueryGenerator.generate(question, source, leads) -> str`                                                                                               | interface             |
| Deduplication                         | `deduplicate(papers) -> DedupResult` (kept records + what merged into them)                                                                             | stub                  |
| Snowballing                           | `snowball(included, refs, run_id) -> (citations, reference leads)`                                                                                      | done                  |
| Retrieval                             | `Retriever.retrieve`, `retrieve_with_fallbacks`, `register_upload`, `mark_not_retrieved`; step `retrieve`; shared `EuropePMCRetriever` (open access) | done; shared stub |
| Parsing                               | `Parser.parse(RetrievalResult) -> Document` incl. supplements and tables; step `parse` + `check_parse`; shared `JatsParser`, `PdfParser` | interface; step done; shared stubs |
| Annotation                            | `Annotator.annotate(Document) -> Annotations`; shared `PubTatorAnnotator` | interface; shared stub |
| Evaluation                            | `summarize_preparation` (hits, records, duplicates removed, retrieval and parse rates); parse fidelity and search recall need gold data not yet defined | done (counts)         |

## 2 Classification — owner: TBD

| Part                       | Interface / function                                                                                | Status    |
| -------------------------- | --------------------------------------------------------------------------------------------------- | --------- |
| Classifier                 | `Classifier.classify(paper, document, task) -> Classification \| WithLeads[Classification]`                                      | interface |
| Task contract              | `ClassificationTask` (labels, multi_label, criteria, abstain label, reasons required)               | done      |
| Metadata-only decisions    | `Classification.document_id = None` (e.g. PubMed publication types)                                 | done      |
| Validation                 | `check(classification, task)`, `check_labels`, `check_evidence`                                     | done      |
| Step                       | `classify(papers, task, classifier, run_id, documents)`                                             | done      |
| Evaluation                 | `score_classification(predicted, gold, task)` (score decisions from any source against gold labels) | done      |
| Evaluation (run and score) | `evaluate_classifier(classifier, benchmark, task_id, n_runs)`                                       | done      |

One interface for title/abstract screening, full-text screening, study type and other
categorization; the task carries the labels and criteria. Multi-model strategies record
the decisions they combined in `Classification.components`.

## 3 Information extraction — owner: TBD

| Part         | Interface / function                                                                                                                                                       | Status               |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------- |
| Form design  | `FormDesigner.draft(instructions, samples) -> ExtractionForm` (draft -> confirmed)                                                                                         | interface            |
| Form filling | `FormExtractor.extract(document, form, annotations) -> list[ExtractionRecord] \| WithLeads[...]`; step `extract` + `check_record` / `check_records` (cardinality, required fields, evidence) | interface; step done |
| Findings     | `AssertionExtractor.extract(document, annotations) -> list[EvidenceAssertion] \| WithLeads[...]`; step `extract_assertions` + `check_assertion`                                              | interface; step done |
| Verification | `Verifier.verify(document, assertions)`                                                                                                                                    | interface            |
| Evaluation   | `score_extraction` (field P/R/F1, maximum matching, replaceable `compare` / `match`, evidence match)                                                                       | done                 |

## 4 Normalization — owners: TBD

| Part       | Interface / function                                                                                                  | Status               |
| ---------- | --------------------------------------------------------------------------------------------------------------------- | -------------------- |
| Normalizer | `Normalizer.normalize(mention, document) -> Grounding \| WithLeads[Grounding]`, declares `vocabularies`; step `normalize` + `check_grounding`; shared `OLSNormalizer` | interface; step done; shared stub |
| Evaluation | `score_normalization` (accuracy, top-k candidate recall, resolved rate, coverage, missing / spurious)                 | done                 |

## Shared layer — owner: TBD

| Part                                                                                                                                                                                                 | Status |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| `schemas/` (contracts), `evidence.py` (locate + check, sentence ids)                                                                                                                                 | done   |
| `llm.py`: `LLMClient` protocol, `OpenRouterClient` default adapter, `CostLedger` (cost per run for any client)                                                                                       | done   |
| `evaluation.metrics`: kappa, sensitivity, consistency, precision / recall / F1                                                                                                                       | done   |
| `review`: `ReviewItem`, `create_review_items`, `select_for_review`, `stale`, `finalize_classification`; one label-set rule (`classification.check_labels`) for decisions, judgments, gold and finals | done   |
| `review`: `create_review_items` for extraction records, assertions and groundings; `finalize` -> `FinalResult` (accept / correct / reject / abstain; consensus = two different reviewers agree)      | done   |
| `compare`: `normalized_compare` (default), `exact_compare`, `tolerant_compare`; shared by review and evaluation                                                                                      | done   |
| `evaluation`: `load_benchmark`, `Benchmark.gold`, `supports`, metrics                                                                                                                                | done   |
