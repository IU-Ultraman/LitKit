"""Module 1, literature search and preparation: find papers, retrieve full texts and
supplementary files, and turn them into Documents that LLMs / VLMs can read.

    search      Searcher, SearchImporter, QueryGenerator, deduplicate, snowball
    retrieval   Retriever, retrieve_with_fallbacks, register_upload, mark_not_retrieved
    parsing     Parser: RetrievalResult -> Document
    annotation  Annotator: Document -> Annotations (sentences, entities)

Each file also holds the implementations every pipeline needs (stubs for now, raising
NotImplementedError): search: PubMedSearcher, EuropePMCSearcher, ArxivSearcher,
RisImporter; retrieval: EuropePMCRetriever (open access); parsing: JatsParser, PdfParser;
annotation: PubTatorAnnotator.
"""
