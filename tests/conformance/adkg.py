"""Sample adapter: ad-kg records -> LitKit records.

Lives here only to check that LitKit's contracts carry what ad-kg produces; it belongs in
ad-kg once ad-kg adopts LitKit. Shared meaning goes into LitKit fields; ad-kg-only
meaning (certainty levels, claim kind, Biolink qualifiers, grounding decision kinds, ...)
goes into extensions["ad-kg"].
"""
from __future__ import annotations

from litkit import evidence
from litkit.schemas import (
    Classification,
    ClassificationTask,
    ConceptMention,
    Document,
    EvidenceAssertion,
    Grounding,
    NormalizedConcept,
    Paper,
    Provenance,
    Qualifiers,
)

NS = "ad-kg"
# ad-kg records no parser version at fetch time (its stage manifests start at `study`).
PARSER_VERSION_UNRECORDED = "unrecorded"

STUDY_DESIGNS = [  # ad-kg config/study_designs.yaml
    "randomized_controlled_trial", "interventional_trial", "observational", "prospective_cohort",
    "retrospective_cohort", "cohort", "case_control", "nested_case_control", "cross_sectional", "longitudinal",
    "case_report_or_series", "postmortem_neuropathology", "genetic_association", "animal_experiment",
    "in_vitro_experiment", "cell_based_experiment", "computational_analysis", "systematic_review",
    "meta_analysis", "scoping_review", "narrative_review", "other",
]
REVIEW_TYPES = [  # ad-kg Eligibility.label
    "systematic_review", "meta_analysis", "sr_and_ma", "umbrella_review", "narrative_review",
    "scoping_review", "primary_study", "protocol", "not_ad_focused", "other",
]
VERIFICATION = {"pending": "unverified", "supported": "verified", "corrected": "verified", "unsupported": "rejected"}


def prov(producer: str, run_id: str = "adkg-sample") -> Provenance:
    return Provenance(producer=producer, run_id=run_id)


def paper(meta: dict) -> Paper:
    return Paper(
        paper_id=f"PMID:{meta['pmid']}",
        title=meta["title"],
        abstract=meta.get("abstract") or None,
        doi=meta.get("doi"),
        pmid=meta["pmid"],
        pmcid=meta.get("pmcid"),
        year=int(meta["year"]) if str(meta.get("year", "")).isdigit() else None,
        journal=meta.get("journal") or None,
        source="pubmed",
        extensions={NS: {"publication_types": meta.get("publication_types", []), "mesh": meta.get("mesh", [])}},
    )


def document(doc: dict) -> Document:
    """doc.json maps one to one: same canonical text, offsets, ids, citations, references."""
    return Document(
        document_id=doc["doc_id"],
        paper_id=f"PMID:{doc['pmid']}",
        kind=doc["scope"],
        title=doc["title"],
        text=doc["text"],
        sections=doc["sections"],
        citations=doc["citations"],
        references=doc["references"],
        parser=doc["source"]["route"],
        parser_version=PARSER_VERSION_UNRECORDED,
        licence=doc["source"].get("licence") or None,
        provenance=prov("adkg.fetch"),
        extensions={NS: {"retrieved": doc["source"].get("retrieved", "")}},
    )


STUDY_TYPE = ClassificationTask(
    task_id="study-type",
    input="abstract",
    instructions="Article-level study design of the paper's own results.",
    labels=STUDY_DESIGNS,
    multi_label=True,
)

REVIEW_TYPE = ClassificationTask(
    task_id="review-eligibility",
    input="abstract",
    instructions="Is this an Alzheimer's disease systematic review or meta-analysis? Label its type.",
    labels=REVIEW_TYPES,
)


def study_type(st: dict, doc: Document | None) -> Classification:
    """PubMed publication types decide without a document (document_id None); otherwise the
    agent read the abstract and its quote is located there."""
    from_metadata = st["source"] == "pubmed_publication_type"
    spans = [] if from_metadata or not st["quote"] or doc is None else evidence.locate(st["quote"], doc)
    return Classification(
        decision_id=f"study-type:{st['pmid']}",
        paper_id=f"PMID:{st['pmid']}",
        document_id=None if from_metadata else doc.document_id,
        task_id=STUDY_TYPE.task_id,
        task_hash=STUDY_TYPE.hash(),
        labels=st["designs"],
        evidence=spans,
        rationale=st["rationale"],
        provenance=prov(f"adkg.study_type:{st['source']}"),
        extensions={NS: {k: st[k] for k in ("study_design_codes", "evidence_settings", "quote", "problems")}},
    )


def eligibility(review: dict, abstract_doc: Document) -> Classification:
    e = review["eligibility"]
    [span] = evidence.locate(e["quote"], abstract_doc) if e["quote"] else [None]
    return Classification(
        decision_id=f"eligibility:{review['pmid']}",
        paper_id=f"PMID:{review['pmid']}",
        document_id=abstract_doc.document_id,
        task_id=REVIEW_TYPE.task_id,
        task_hash=REVIEW_TYPE.hash(),
        labels=[e["label"]],
        evidence=[span] if span else [],
        rationale=e["reason"],
        provenance=prov(f"adkg.discovery:{e['decided_by']}"),
        extensions={NS: {"eligible": e["eligible"], "cadro_themes": review.get("cadro_themes", []),
                         "manual_exception": review.get("manual_exception", False)}},
    )


def _endpoint(f: dict, side: str) -> ConceptMention:
    e = f[side]
    return ConceptMention(mention_id=f"{f['finding_id']}:{side}", text=e["text"], type=e["role"])


def assertion(f: dict, doc: Document) -> EvidenceAssertion:
    """Each quote must locate exactly once inside the finding's sentences."""
    spans = []
    for q in f["supporting_text"]:
        found = evidence.locate(q, doc, within=f["sentence_ids"])
        if len(found) != 1:
            raise ValueError(f"{f['finding_id']}: quote {q[:60]!r} located {len(found)} times")
        spans.append(found[0])
    s = f.get("statistics") or {}
    adkg_only = {k: f[k] for k in (
        "claim_kind", "certainty", "knowledge_level", "evidence_setting", "study_design", "statistics",
        "context", "mechanism", "citation_markers", "qualified_predicate", "origin", "verification",
        "paragraph_id", "sentence_ids") if k in f}
    adkg_only["endpoints"] = {side: {k: f[side].get(k) for k in ("resolved", "aspect", "direction")}
                              for side in ("subject", "object")}
    return EvidenceAssertion(
        assertion_id=f["finding_id"],
        paper_id=f"PMID:{f['pmid']}",
        subject=_endpoint(f, "subject"),
        predicate=f["predicate"],
        object=_endpoint(f, "object"),
        negated=f["negated"],
        evidence=spans,
        qualifiers=Qualifiers(effect_measure=s.get("effect_type"), effect_value=s.get("effect_size"),
                              ci_lower=s.get("ci_lower"), ci_upper=s.get("ci_upper"), p_value=s.get("p_value")),
        verification=VERIFICATION[f["verification"]],
        provenance=prov(f"adkg.{f.get('origin', 'extractor')}"),
        extensions={NS: adkg_only},
    )


def _concept(c: dict) -> NormalizedConcept:
    return NormalizedConcept(vocabulary=c["curie"].split(":", 1)[0], concept_id=c["curie"],
                             concept_name=c.get("label") or c["curie"], source=c.get("source") or None)


def grounding(g: dict) -> Grounding:
    """One ad-kg mention_key (a wording shared by several findings of a paper) -> one Grounding.
    An atomic decision selects a concept; composed and unresolved decisions select none
    in LitKit terms and keep the ad-kg decision in extensions."""
    d = g.get("decision") or {}
    candidates = [_concept(c) for c in g["candidates"]]
    selected = None
    if d.get("kind") == "atomic":
        selected = next((c for c in candidates if c.concept_id == d["curie"]), None)
        if selected is None:  # set by an ad-kg rule (e.g. APOE genotypes) without a candidate search
            selected = NormalizedConcept(vocabulary=d["curie"].split(":", 1)[0], concept_id=d["curie"],
                                         concept_name=g.get("resolved") or g["text"], source="ad-kg:rule")
            candidates.append(selected)
    return Grounding(
        grounding_id=g["mention_key"],
        paper_id=f"PMID:{g['pmid']}",
        document_id=f"PMID:{g['pmid']}",  # ad-kg grounds mentions of the paper's doc.json (doc_id)
        mention_id=g["mention_key"],
        candidates=candidates,
        selected=selected,
        provenance=prov("adkg.grounding"),
        extensions={NS: {k: g.get(k) for k in ("text", "resolved", "role", "context", "finding_ids", "decision",
                                              "node_id", "post_check")}},
    )
