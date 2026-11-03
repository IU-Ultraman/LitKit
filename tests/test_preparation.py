from conftest import prov

from litkit.preparation.retrieval import mark_not_retrieved, register_upload, retrieve_with_fallbacks
from litkit.preparation.search import snowball
from litkit.schemas import Artifact, Citation, Paper, RetrievalAttempt

PAPER = Paper(paper_id="p1", title="T", doi="10.1/x")


class Broken:
    name = "broken"

    def retrieve(self, paper, out_dir):
        raise RuntimeError("down")


class Missing:
    name = "missing"

    def retrieve(self, paper, out_dir):
        return RetrievalAttempt(paper_id=paper.paper_id, source=self.name, status="not_found", provenance=prov())


class Found:
    name = "pmc-oa"

    def retrieve(self, paper, out_dir):
        main = Artifact(role="main", format="jats-xml", path="p1.xml", sha256="0" * 64)
        return RetrievalAttempt(
            paper_id=paper.paper_id, source=self.name, status="retrieved", artifacts=[main], provenance=prov()
        )


def test_fallbacks_keep_every_attempt(tmp_path):
    r = retrieve_with_fallbacks(PAPER, [Broken(), Missing(), Found()], tmp_path, "r1")
    assert (r.status, r.source, r.main.path) == ("retrieved", "pmc-oa", "p1.xml")
    assert [a.status for a in r.attempts] == ["error", "not_found", "retrieved"]


def test_upload_after_all_sources_fail(tmp_path):
    r = retrieve_with_fallbacks(PAPER, [Missing()], tmp_path, "r1")
    assert r.status == "needs_upload"
    pdf = tmp_path / "p1.pdf"
    pdf.write_bytes(b"%PDF")
    up = register_upload("p1", pdf, "r2", attempts=r.attempts)
    assert (up.status, up.main.format, len(up.attempts)) == ("retrieved", "pdf", 1)
    assert mark_not_retrieved(r, "r3").status == "not_retrieved"


def test_snowball_returns_citations_and_reference_leads():
    cited = Paper(paper_id="c1", title="Cited", pmid="123")

    class Refs:
        def references(self, paper):
            return [(Citation(citing_paper_id=paper.paper_id, cited_paper_id="c1", provenance=prov()), cited)]

    citations, leads = snowball([PAPER], Refs(), "r1")
    assert [c.cited_paper_id for c in citations] == ["c1"]
    [lead] = leads
    assert (lead.kind, lead.value, lead.found_in, lead.status) == ("reference", "123", "p1", "proposed")
