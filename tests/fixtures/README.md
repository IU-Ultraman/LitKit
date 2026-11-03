# Conformance samples

Small real samples used by `tests/test_conformance.py` to check that LitKit's contracts
carry what each pipeline produces.

`adkg/` — from ad-kg (`/Projects/OmniBioTwin/ad-kg/data`), paper PMID 42605139
(Gantenerumab for Early Alzheimer's Disease, Brain and Behavior), full text CC BY 4.0 as
stated in its `doc.json`:
`doc.json`, `meta.json`, `study.json` as written by ad-kg; 6 of its 108 verified findings
(two negated, two citing several sentences, two with statistics); one atomic and one
unresolved grounding record; its line of `reviews.jsonl`.

`prisma-arp/` — `criteria.md` and `all_records_dedup.json` are PRISMA-ARP's own test
fixture (`tests/fixtures/mini-slug/`). PRISMA-ARP keeps no run outputs in its repository,
so `abstract_screening*.jsonl`, `extraction-form-v1.md` and `extraction_training.jsonl`
were written for these five papers in PRISMA-ARP's formats; the screening files validate
against PRISMA-ARP's own models (`prisma.schemas.AbstractLLMRecord`, `HumanRecord`,
`FinalRecord`).
