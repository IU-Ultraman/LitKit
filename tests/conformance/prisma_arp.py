"""Sample adapter: PRISMA-ARP records -> LitKit records.

Lives here only to check that LitKit's contracts carry what PRISMA-ARP produces; it
belongs in PRISMA-ARP once it adopts LitKit. PRISMA-only fields (pathway, agreement
pattern, its sha1 criteria hash, ...) go into extensions["prisma-arp"].
"""
from __future__ import annotations

import re
from pathlib import Path

from litkit import evidence
from litkit.schemas import (
    Classification,
    ClassificationTask,
    Criterion,
    Document,
    ExtractionField,
    ExtractionForm,
    ExtractionRecord,
    HumanJudgment,
    Paper,
    Provenance,
)

NS = "prisma-arp"
CONFIDENCE = {"high": 0.9, "low": 0.5}  # PRISMA's two levels on LitKit's 0-1 scale
VALUE_TYPES = {"integer": "number", "float": "number", "number": "number", "text": "text", "string": "text",
               "boolean": "boolean", "enum": "category", "list": "list"}


def prov(producer: str, model: str | None = None, run_id: str = "prisma-sample") -> Provenance:
    return Provenance(producer=producer, model=model, run_id=run_id)


def paper(rec: dict) -> Paper:
    return Paper(paper_id=f"PMID:{rec['pmid']}", title=rec["title"], abstract=rec.get("abstract"),
                 doi=rec.get("doi"), pmid=rec["pmid"], year=rec.get("year"), journal=rec.get("journal"))


def task(criteria_md: Path, stage: str) -> ClassificationTask:
    """criteria.md (## Research question / ## Framework / numbered inclusion and exclusion
    lists) -> a screening task; criterion ids I1.., E1.. follow the list numbers."""
    section, rq, framework, inc, exc = None, [], "", [], []
    for line in criteria_md.read_text().splitlines():
        low = line.strip().lower()
        if low.startswith("## "):
            section = low[3:]
            continue
        if not line.strip():
            continue
        if section == "research question":
            rq.append(line.strip())
        elif section == "framework" and not framework:
            framework = line.strip()
        elif section in ("inclusion criteria", "exclusion criteria") and (m := re.match(r"\s*(\d+)\.\s+(.+)", line)):
            (inc if section.startswith("inclusion") else exc).append(m.group(2).strip())
    return ClassificationTask(
        task_id=f"{stage}-screening",
        input=stage,
        instructions=f"Research question: {' '.join(rq)}\nFramework: {framework}",
        labels=["include", "exclude", "unsure"],
        criteria=[Criterion(id=f"I{i}", kind="inclusion", text=t) for i, t in enumerate(inc, 1)]
        + [Criterion(id=f"E{i}", kind="exclusion", text=t) for i, t in enumerate(exc, 1)],
        abstain_label="unsure",
        reasons_required_for=["exclude"] if stage == "fulltext" else [],
    )


def criterion_ids(text: str | None) -> list[str]:
    """PRISMA writes e.g. "Exclusion #1 (Editorials, ...)"; LitKit cites criterion ids."""
    return [f"{kind[0].upper()}{n}" for kind, n in re.findall(r"(Inclusion|Exclusion)\s*#\s*(\d+)", text or "", re.IGNORECASE)]


def _part(role: str, d: dict, rec: dict, t: ClassificationTask, doc: Document) -> Classification:
    return Classification(
        decision_id=f"{rec['paper_id']}:{role}",
        paper_id=rec["paper_id"],
        document_id=doc.document_id,
        task_id=t.task_id,
        task_hash=t.hash(),
        labels=[d["decision"]],
        failed_criteria=criterion_ids(d.get("failed_criterion")) if d["decision"] == "exclude" else [],
        rationale=d.get("rationale") or d.get("reasoning", ""),
        confidence=CONFIDENCE[d["confidence"]],
        provenance=prov(f"lit-screen-abstract.{role}", model=d["model"]),
    )


def screening(rec: dict, t: ClassificationTask, doc: Document) -> Classification:
    """AbstractLLMRecord -> one Classification; reviewer A, B, their reconsidered
    decisions and the judge become components."""
    roles = ("reviewer_a", "reviewer_b", "reviewer_a_post", "reviewer_b_post", "judge")
    parts = [_part(r, rec[r], rec, t, doc) for r in roles if rec.get(r)]
    final = rec["final_decision"]
    return Classification(
        decision_id=f"{rec['paper_id']}:final",
        paper_id=rec["paper_id"],
        document_id=doc.document_id,
        task_id=t.task_id,
        task_hash=t.hash(),
        labels=[final],
        failed_criteria=criterion_ids(rec.get("failed_criterion")) if final == "exclude" else [],
        rationale=(rec.get("judge") or rec["reviewer_a"]).get("reasoning") or rec["reviewer_a"]["rationale"],
        confidence=CONFIDENCE[rec["final_confidence"]],
        components=parts,
        provenance=prov("lit-screen-abstract.dual+judge"),
        extensions={NS: {k: rec.get(k) for k in ("criteria_hash", "pathway", "agreement_pattern",
                                                 "llm_flagged_for_human", "failed_criterion", "timestamp")}},
    )


def human(rec: dict, t: ClassificationTask) -> HumanJudgment:
    """A PRISMA reviewer decides on their own (no accept/correct of a model output), after
    seeing the LLM context when llm_context_seen is not empty."""
    return HumanJudgment(
        reviewer=rec["reviewer"],
        purpose="correction",
        subject_kind="classification",
        paper_id=rec["paper_id"],
        subject_key=t.task_id,
        context_hash=t.hash(),
        value=rec["decision"],
        failed_criteria=criterion_ids(rec.get("failed_criterion")) if rec["decision"] == "exclude" else [],
        saw_model_output=bool(rec.get("llm_context_seen")),
        notes=rec.get("notes", ""),
        created_at=rec["timestamp"],
    )


def extraction_form(md: Path) -> ExtractionForm:
    """extraction-form-vN.md: ### <field>, Definition: ..., Value type: ..."""
    fields, cur = [], None
    for line in md.read_text().splitlines():
        if line.startswith("### "):
            cur = {"name": line[4:].strip(), "description": "", "type": "text"}
            fields.append(cur)
        elif cur and (m := re.match(r"(?i)definition\s*:\s*(.+)", line)):
            cur["description"] = m.group(1).strip()
        elif cur and (m := re.match(r"(?i)value\s*type\s*:\s*(.+)", line)):
            cur["type"] = VALUE_TYPES.get(m.group(1).strip().lower(), "text")
    version = int(re.search(r"v(\d+)", md.name).group(1))
    return ExtractionForm(form_id="prisma-form", version=version, status="confirmed",
                          fields=[ExtractionField(**f) for f in fields])


def _value(raw: str | None, field: ExtractionField):
    if raw in (None, ""):
        return None
    return float(raw) if field.type == "number" else raw


def extraction(rec: dict, form: ExtractionForm, doc: Document) -> ExtractionRecord:
    """lit-extract record -> ExtractionRecord; extractors and judge become components; each
    verbatim quote is located in the document the extractors read."""
    field = next(f for f in form.fields if f.name == rec["field"])

    def one(role: str, d: dict) -> ExtractionRecord:
        return ExtractionRecord(
            record_id=f"{rec['paper_id']}:{rec['field']}:{role}", paper_id=rec["paper_id"],
            document_id=doc.document_id, form_id=form.form_id, form_version=rec["form_version"],
            field=rec["field"], value=_value(d.get("value"), field),
            evidence=evidence.locate(d["quote"], doc) if d.get("quote") else [],
            confidence=CONFIDENCE[d["confidence"]], provenance=prov(f"lit-extract.{role}", model=d["model"]),
        )

    parts = [one(r, rec[r]) for r in ("extractor_a", "extractor_b", "judge") if rec.get(r)]
    winner = parts[-1]  # the judge when it was called, else extractor B (agrees with A in this case)
    return winner.model_copy(update={
        "record_id": f"{rec['paper_id']}:{rec['field']}",
        "components": parts,
        "provenance": prov("lit-extract.dual+judge"),
        "extensions": {NS: {k: rec.get(k) for k in ("abstract_only", "agreement_pattern", "conflict_type",
                                                    "human_final", "timestamp")}},
    })
