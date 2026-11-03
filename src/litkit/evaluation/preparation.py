"""Evaluation of module 1: counts that need no gold data (what was found, deduplicated,
retrieved and parsed). Parse fidelity (PDF vs JATS) and true search recall need gold data
that is not defined yet."""
from __future__ import annotations

from collections import Counter

from pydantic import BaseModel

from litkit.results import StepResult
from litkit.schemas import DedupResult, Document, Provenance, RetrievalResult, SearchResult


class PreparationReport(BaseModel):
    hits: int  # sum of the hit counts the databases reported
    records: int  # records actually retrieved from the searches
    duplicates_removed: int | None  # None when no DedupResult was given
    retrieval: dict[str, int]  # count per final status: retrieved / needs_upload / not_retrieved
    retrieval_rate: float | None  # retrieved / all retrieval results; None without results
    # parsed / attempted, where attempted excludes "input" failures (inputs the parser could
    # not take, e.g. not retrieved); None when nothing was attempted
    parse_rate: float | None
    provenance: Provenance


def summarize_preparation(
    *,
    run_id: str,
    searches: list[SearchResult] = (),
    dedup: DedupResult | None = None,
    retrievals: list[RetrievalResult] = (),
    parse: StepResult[Document] | None = None,
) -> PreparationReport:
    """Counts and rates for whatever preparation outputs are given."""
    statuses = Counter(r.status for r in retrievals)
    attempted = len(parse.outputs) + sum(f.stage != "input" for f in parse.failures) if parse else 0
    return PreparationReport(
        hits=sum(s.run.n_results for s in searches),
        records=sum(len(s.papers) for s in searches),
        duplicates_removed=dedup.n_removed if dedup else None,
        retrieval={s: statuses.get(s, 0) for s in ("retrieved", "needs_upload", "not_retrieved")},
        retrieval_rate=statuses["retrieved"] / len(retrievals) if retrievals else None,
        parse_rate=len(parse.outputs) / attempted if attempted else None,
        provenance=Provenance(producer="evaluation.summarize_preparation", run_id=run_id),
    )
