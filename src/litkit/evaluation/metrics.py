"""Metrics shared by every module's evaluation. Rules are in data/README.md."""
from __future__ import annotations

import math
from collections.abc import Hashable, Iterable
from typing import TypeVar

from pydantic import BaseModel

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


def aligned(a: dict[K, V], b: dict[K, V]) -> tuple[list[K], list[V], list[V]]:
    """Keys present in both, sorted, and the two value lists in that order. Use it to
    compare any two raters (person vs person, person vs model) on what both rated."""
    keys = sorted(a.keys() & b.keys())
    return keys, [a[k] for k in keys], [b[k] for k in keys]


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement beyond chance over categorical labels. NaN when undefined: both raters
    use one and the same label throughout.

    Open decision: PRISMA-ARP reports 1.0 in that case, which lets a calibration round of
    all-exclude papers pass a kappa gate. Agree on one rule before pipelines rely on it.
    """
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty lists of the same length")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    expected = sum(a.count(c) * b.count(c) for c in set(a) | set(b)) / n**2
    return math.nan if expected == 1 else (observed - expected) / (1 - expected)


def sensitivity(pred: list[str], gold: list[str], positive: str = "include", lost: str = "exclude") -> float:
    """Share of gold `positive` items the predictor did not label `lost` (any other label,
    e.g. "unsure", keeps the item in the pipeline). NaN when gold has no positives."""
    if len(pred) != len(gold):
        raise ValueError("pred and gold differ in length")
    kept = [p != lost for p, g in zip(pred, gold, strict=True) if g == positive]
    return sum(kept) / len(kept) if kept else math.nan


def run_consistency(runs: list[list[str]]) -> float:
    """Share of items that get the same label in every run of one setup.
    runs[r][i] is run r's label for item i."""
    if len(runs) < 2 or len({len(r) for r in runs}) != 1 or not runs[0]:
        raise ValueError("need at least two non-empty runs over the same items")
    return sum(len(set(labels)) == 1 for labels in zip(*runs, strict=True)) / len(runs[0])


class PRF(BaseModel):
    """Precision, recall and F1 with the counts behind them. A score is NaN when its
    denominator is zero (e.g. precision with no predictions)."""

    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


def prf(tp: int, fp: int, fn: int) -> PRF:
    precision = tp / (tp + fp) if tp + fp else math.nan
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else math.nan
    return PRF(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1)


def prf_sets(pred: Iterable[Hashable], gold: Iterable[Hashable]) -> PRF:
    """Micro P/R/F1 of a predicted set of items against a gold set, e.g. items =
    (paper_id, label) pairs for multi-label classification, (paper_id, field, value)
    for extraction, or (paper_id, subject, predicate, object) for assertions."""
    p, g = set(pred), set(gold)
    return prf(len(p & g), len(p - g), len(g - p))
