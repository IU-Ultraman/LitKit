"""Evaluation, shared by all modules: scoring only (outputs from any source + gold ->
report); running implementations is the step entry points' job.

Shared: the dataset format and loader (benchmark), gold rule, metrics, comparators
(litkit.compare). Per module: classification (score_classification, evaluate_classifier), extraction
(score_extraction), normalization (score_normalization), preparation
(summarize_preparation).
"""
from litkit.evaluation.benchmark import Benchmark, load_benchmark
from litkit.evaluation.classification import (
    ClassificationReport,
    ClassificationScore,
    evaluate_classifier,
    score_classification,
)
from litkit.evaluation.extraction import ExtractionReport, score_extraction
from litkit.evaluation.metrics import PRF, aligned, cohen_kappa, prf, prf_sets, run_consistency, sensitivity
from litkit.evaluation.normalization import NormalizationReport, score_normalization
from litkit.evaluation.preparation import PreparationReport, summarize_preparation

__all__ = [
    "PRF", "Benchmark", "ClassificationReport",
    "ClassificationScore", "ExtractionReport", "NormalizationReport", "PreparationReport",
    "aligned", "cohen_kappa", "evaluate_classifier", "load_benchmark", "prf", "prf_sets", "run_consistency",
    "score_classification",
    "score_extraction", "score_normalization", "sensitivity", "summarize_preparation",
]
