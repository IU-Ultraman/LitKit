"""Evaluation of module 4: score groundings against gold labels, aligned by mention_id.

Scoring only: pass groundings from any source. Concepts are the same when vocabulary and
concept_id are. Candidates are taken in the order the normalizer ranked them (best
first); top-k is the first k, never re-ranked by score.
"""
from __future__ import annotations

import math

from pydantic import BaseModel

from litkit.schemas import Grounding, NormalizationLabel, Provenance


class NormalizationReport(BaseModel):
    n_gold: int
    n_aligned: int  # gold mentions with a prediction
    coverage: float  # n_aligned / n_gold; read accuracy together with it
    # On aligned mentions: the selected concept is one of the gold concepts, or the gold
    # lists none and nothing was selected (correct abstention).
    accuracy: float
    # On aligned mentions whose gold lists at least one concept: a gold concept is among
    # the first k candidates. Mentions without a suitable concept are not in the denominator.
    candidate_recall: dict[int, float]
    resolved_rate: float  # on aligned mentions: share with a selected concept
    errors: list[str]  # aligned mention_ids scored wrong
    missing: list[str]  # gold mention_ids without a prediction
    spurious: list[str]  # predicted mention_ids without gold
    provenance: Provenance


def _key(c) -> tuple[str, str]:
    return (c.vocabulary, c.concept_id)


def _unique(items, what: str) -> dict:
    out = {x.mention_id: x for x in items}
    if len(out) != len(items):
        raise ValueError(f"duplicate mention_id among {what}")
    return out


def score_normalization(
    predicted: list[Grounding],
    gold: list[NormalizationLabel],
    *,
    run_id: str,
    k: tuple[int, ...] = (1, 5, 10),
) -> NormalizationReport:
    """Accuracy, top-k candidate recall and resolved rate on the aligned mentions, with
    coverage and the missing / spurious mention ids so a high score on few aligned
    mentions cannot hide what was not predicted."""
    preds, golds = _unique(predicted, "predictions"), _unique(gold, "gold labels")
    aligned = sorted(preds.keys() & golds.keys())
    errors, recall_hits = [], dict.fromkeys(k, 0)
    with_concepts = resolved = 0
    for m in aligned:
        g, p = golds[m], preds[m]
        accepted = {_key(c) for c in g.concepts}
        resolved += p.selected is not None
        correct = (p.selected is None) if not accepted else (p.selected is not None and _key(p.selected) in accepted)
        if not correct:
            errors.append(m)
        if accepted:
            with_concepts += 1
            ranked = [_key(c) for c in p.candidates]
            for n in k:
                recall_hits[n] += bool(accepted & set(ranked[:n]))

    def share(x: int, total: int) -> float:
        return x / total if total else math.nan

    return NormalizationReport(
        n_gold=len(golds),
        n_aligned=len(aligned),
        coverage=share(len(aligned), len(golds)),
        accuracy=share(len(aligned) - len(errors), len(aligned)),
        candidate_recall={n: share(hits, with_concepts) for n, hits in recall_hits.items()},
        resolved_rate=share(resolved, len(aligned)),
        errors=errors,
        missing=sorted(golds.keys() - preds.keys()),
        spurious=sorted(preds.keys() - golds.keys()),
        provenance=Provenance(producer="evaluation.score_normalization", run_id=run_id),
    )
