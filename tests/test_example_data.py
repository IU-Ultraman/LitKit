"""data/example: a small synthetic dataset in the benchmark format, usable by every module's evaluation."""
from pathlib import Path

from conftest import decision, prov

from litkit import evidence
from litkit.evaluation import evaluate_classifier, load_benchmark, score_extraction, score_normalization
from litkit.schemas import Grounding

DATA = Path(__file__).resolve().parents[1] / "data"


def test_example_loads_for_every_module_and_gold_follows_the_rules():
    b = load_benchmark("example", DATA)
    assert b.supports() == ["preparation", "classification", "extraction", "normalization"]
    assert b.hash() == load_benchmark("example", DATA).hash()
    # ex3: reviewers disagree, "final" decides; ex5: only unsure, no gold label
    unsure = {"unsure"}
    assert b.gold("classification", "abstract-screening", exclude=unsure) == {
        "ex1": ["include"], "ex2": ["exclude"], "ex3": ["include"], "ex4": ["include"]}
    assert b.gold("classification", "fulltext-screening", exclude=unsure) == {
        "ex1": ["include"], "ex3": ["exclude"], "ex4": ["include"]}
    for doc in b.documents.values():
        assert all(t.id for _, _, t in doc.sentences())
    for r in b.extraction_gold:
        for span in r.evidence:
            evidence.check(span, b.documents[r.paper_id])


def test_example_runs_through_each_evaluation(monkeypatch, tmp_path):
    monkeypatch.setenv("LITKIT_LLM_LOG", str(tmp_path / "calls.jsonl"))
    b = load_benchmark("example", DATA)

    class Keyword:
        strategy = "keyword"

        def classify(self, paper, document, task):
            text = f"{paper.title} {paper.abstract}".lower()
            hit = any(k in text for k in ("trial", "causal question", "effectiveness"))
            return decision(task, "include" if hit else "exclude", paper_id=paper.paper_id,
                            document_id=document.document_id, failed_criteria=[] if hit else ["I2"])

    report = evaluate_classifier(Keyword(), b, "abstract-screening", n_runs=1)
    assert (report.n_papers, report.sensitivity[0], report.kappa[0]) == (4, 1.0, 1.0)

    assert score_extraction(b.extraction_gold, b.extraction_gold, b.extraction_form, run_id="e").overall.f1 == 1.0
    perfect = [Grounding(grounding_id=n.mention_id, paper_id=n.paper_id, mention_id=n.mention_id,
                         candidates=n.concepts, selected=n.concepts[0] if n.concepts else None, provenance=prov())
               for n in b.normalization_gold]
    n = score_normalization(perfect, b.normalization_gold, run_id="n")
    assert (n.accuracy, n.coverage) == (1.0, 1.0)
