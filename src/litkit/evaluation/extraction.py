"""Evaluation of module 3: score extraction records against gold records.

Scoring only: pass outputs from any source (an `extract` StepResult or a pipeline's own
records). Records are grouped by (paper, document, form, version, field); within a group
reported gold and reported predicted records are paired one to one by a maximum
matching, so input order never costs a pair.

- matched pair: true positive
- unmatched predicted value: false positive (also when gold says "not reported")
- unmatched gold value: false negative (also when the prediction says "not reported")
- both "not reported": correct, not counted in P/R/F1 (reported in agreed_not_reported)
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from pydantic import BaseModel

from litkit.compare import Comparator, normalized_compare
from litkit.evaluation.metrics import PRF, prf
from litkit.schemas import EvidenceSpan, ExtractionField, ExtractionForm, ExtractionRecord, Provenance

Matcher = Callable[[ExtractionRecord, ExtractionRecord, ExtractionField], bool]  # (gold, predicted, field)


class ExtractionReport(BaseModel):
    overall: PRF  # micro over all fields
    per_field: dict[str, PRF]
    agreed_not_reported: int  # groups where gold and prediction both say "not reported"
    # Of matched pairs whose gold record has evidence: the share whose predicted evidence
    # overlaps it (same document, overlapping character range). None if there are none.
    evidence_match: float | None
    missed: list[str]  # gold record_ids without a predicted match
    spurious: list[str]  # predicted record_ids without a gold match
    provenance: Provenance


def _max_matching(
    gold: list[ExtractionRecord], pred: list[ExtractionRecord], pair: Matcher, field: ExtractionField
) -> list[tuple[int, int]]:
    """Maximum bipartite matching (augmenting paths); returns (gold index, pred index) pairs."""
    edges = [[j for j, p in enumerate(pred) if pair(g, p, field)] for g in gold]
    owner: dict[int, int] = {}  # pred index -> gold index

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j not in seen:
                seen.add(j)
                if j not in owner or augment(owner[j], seen):
                    owner[j] = i
                    return True
        return False

    for i in range(len(gold)):
        augment(i, set())
    return sorted((i, j) for j, i in owner.items())


def _overlaps(a: list[EvidenceSpan], b: list[EvidenceSpan]) -> bool:
    return any(x.document_id == y.document_id and x.start < y.end and y.start < x.end for x in a for y in b)


def score_extraction(
    predicted: list[ExtractionRecord],
    gold: list[ExtractionRecord],
    form: ExtractionForm,
    *,
    run_id: str,
    compare: Comparator = normalized_compare,
    match: Matcher | None = None,
) -> ExtractionReport:
    """P/R/F1 per field and overall, evidence match, and the unmatched record ids.

    compare(gold_value, predicted_value, field) decides value equality (default:
    normalized_compare). match(gold, predicted, field) replaces the whole pairing rule,
    e.g. to also require the same occurrence or overlapping evidence; by default it calls
    compare on the two values. Raises ValueError for records of another form or version,
    fields not in the form, or duplicate record_ids.
    """
    fields = {f.name: f for f in form.fields}
    for side, records in (("predicted", predicted), ("gold", gold)):
        ids = [r.record_id for r in records]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate record_id among {side} records")
        for r in records:
            if (r.form_id, r.form_version) != (form.form_id, form.version):
                raise ValueError(f"{side} record {r.record_id} is for form {r.form_id} v{r.form_version}, "
                                 f"not {form.form_id} v{form.version}")
            if r.field not in fields:
                raise ValueError(f"{side} record {r.record_id}: field {r.field!r} is not in the form")
    pair = match or (lambda g, p, f: compare(g.value, p.value, f))

    def groups(records: list[ExtractionRecord]) -> dict[tuple, list[ExtractionRecord]]:
        out: dict[tuple, list[ExtractionRecord]] = defaultdict(list)
        for r in records:
            out[(r.paper_id, r.document_id, r.form_id, r.form_version, r.field)].append(r)
        return out

    g_groups, p_groups = groups(gold), groups(predicted)
    counts = {name: [0, 0, 0] for name in fields}  # tp, fp, fn
    agreed_nr = evidence_pairs = evidence_hits = 0
    missed, spurious = [], []
    for key in sorted(g_groups.keys() | p_groups.keys()):
        field = fields[key[-1]]
        gs, ps = g_groups.get(key, []), p_groups.get(key, [])
        g_rep = [r for r in gs if r.status == "reported"]
        p_rep = [r for r in ps if r.status == "reported"]
        if not g_rep and not p_rep and any(r.status == "not_reported" for r in gs) \
                and any(r.status == "not_reported" for r in ps):
            agreed_nr += 1
        pairs = _max_matching(g_rep, p_rep, pair, field)
        c = counts[field.name]
        c[0] += len(pairs)
        c[1] += len(p_rep) - len(pairs)
        c[2] += len(g_rep) - len(pairs)
        matched_g, matched_p = {i for i, _ in pairs}, {j for _, j in pairs}
        missed += [r.record_id for i, r in enumerate(g_rep) if i not in matched_g]
        spurious += [r.record_id for j, r in enumerate(p_rep) if j not in matched_p]
        for i, j in pairs:
            if g_rep[i].evidence:
                evidence_pairs += 1
                evidence_hits += _overlaps(g_rep[i].evidence, p_rep[j].evidence)

    tp, fp, fn = (sum(c[k] for c in counts.values()) for k in range(3))
    return ExtractionReport(
        overall=prf(tp, fp, fn),
        per_field={name: prf(*c) for name, c in counts.items()},
        agreed_not_reported=agreed_nr,
        evidence_match=evidence_hits / evidence_pairs if evidence_pairs else None,
        missed=missed,
        spurious=spurious,
        provenance=Provenance(producer="evaluation.score_extraction", run_id=run_id),
    )
