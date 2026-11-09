"""Shared preparation implementations are stubs until they are written: each raises
NotImplementedError, and each declares what its interface needs."""
import pytest

from litkit.preparation import importers, parsers, retrievers, searchers
from litkit.preparation.search import deduplicate

CALLS = [
    lambda: searchers.PubMedSearcher().search("q", 1),
    lambda: searchers.EuropePMCSearcher().search("q", 1),
    lambda: searchers.ArxivSearcher().search("q", 1),
    lambda: importers.RisImporter().load(None, "embase", "q", None, "r"),
    lambda: retrievers.EuropePMCRetriever().retrieve(None, None),
    lambda: parsers.JatsParser().parse(None),
    lambda: parsers.PdfParser().parse(None),
    lambda: deduplicate([]),
]


@pytest.mark.parametrize("call", CALLS)
def test_stub_not_implemented(call):
    with pytest.raises(NotImplementedError):
        call()


def test_stubs_declare_their_interface_attributes():
    assert [s.source for s in (searchers.PubMedSearcher(), searchers.EuropePMCSearcher(),
                               searchers.ArxivSearcher())] == ["pubmed", "europepmc", "arxiv"]
    assert importers.RisImporter.format == "ris" and retrievers.EuropePMCRetriever.name == "europepmc"
    assert parsers.JatsParser().formats == {"jats-xml"} and parsers.PdfParser().formats == {"pdf"}
