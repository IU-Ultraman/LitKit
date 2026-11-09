"""Shared implementations are stubs until they are written: each raises
NotImplementedError, and each declares what its interface needs."""
import pytest

from litkit import normalization
from litkit.preparation import annotation, parsing, retrieval, search

CALLS = [
    lambda: search.PubMedSearcher().search("q", 1),
    lambda: search.EuropePMCSearcher().search("q", 1),
    lambda: search.ArxivSearcher().search("q", 1),
    lambda: search.RisImporter().load(None, "embase", "q", None, "r"),
    lambda: search.deduplicate([]),
    lambda: retrieval.EuropePMCRetriever().retrieve(None, None),
    lambda: parsing.JatsParser().parse(None),
    lambda: parsing.PdfParser().parse(None),
    lambda: annotation.PubTatorAnnotator().annotate(None),
    lambda: normalization.OLSNormalizer({"MONDO"}).normalize(None, None),
]


@pytest.mark.parametrize("call", CALLS)
def test_stub_not_implemented(call):
    with pytest.raises(NotImplementedError):
        call()


def test_stubs_declare_their_interface_attributes():
    assert [s.source for s in (search.PubMedSearcher(), search.EuropePMCSearcher(),
                               search.ArxivSearcher())] == ["pubmed", "europepmc", "arxiv"]
    assert search.RisImporter.format == "ris" and retrieval.EuropePMCRetriever.name == "europepmc"
    assert parsing.JatsParser().formats == {"jats-xml"} and parsing.PdfParser().formats == {"pdf"}
    assert annotation.PubTatorAnnotator.name == "pubtator3"
    assert normalization.OLSNormalizer({"MONDO", "CHEBI"}).vocabularies == {"MONDO", "CHEBI"}
