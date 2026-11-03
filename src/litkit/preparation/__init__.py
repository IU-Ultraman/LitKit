"""Module 1, literature search and preparation: find papers, retrieve full texts and
supplementary files, and turn them into Documents that LLMs / VLMs can read.

    search      Searcher, SearchImporter, QueryGenerator, deduplicate, snowball
    retrieval   Retriever, retrieve_with_fallbacks, register_upload, mark_not_retrieved
    parsing     Parser: RetrievalResult -> Document
    annotation  Annotator: Document -> Annotations (sentences, entities)
"""
