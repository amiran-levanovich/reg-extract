# Document Extraction Pipelines: Resources

## Knowledge

- [Article: "Introducing Contextual Retrieval" (Anthropic)](https://www.anthropic.com/news/contextual-retrieval)
  Primary source. Clear explanation of chunking, embeddings, BM25, hybrid search, reranking, with measured failure rates. Use for: retrieval stage, why exact identifiers (article numbers, IDs) break pure embedding search.
- [Cookbook: Contextual embeddings guide (Anthropic)](https://platform.claude.com/cookbook/capabilities-contextual-embeddings-guide)
  Runnable version of the above, including how they measure retrieval (Pass@k). Use for: retrieval evaluation.
- [Paper: ExtractBench (LlamaIndex, arXiv 2602.12247)](https://arxiv.org/html/2602.12247)
  PDF-to-JSON benchmark. Per-field scoring, null handling, "value F1" vs "grounding F1". Use for: how to evaluate structured extraction.
- [Paper: Schema-grounded extraction (arXiv 2604.27906)](https://arxiv.org/pdf/2604.27906)
  Shows field-level F1 ~97.5% vs object-level accuracy ~62.7% on the same system. Use for: why one metric lies, error taxonomy (missing, wrong value, null-vs-value, normalisation).
- [Paper: PDF parsing and chunking for financial QA (arXiv 2604.12047)](https://arxiv.org/pdf/2604.12047)
  Empirical parser comparison (PyMuPDF, pdfplumber, Unstructured, pypdf...). Use for: parser choice, tables.
- [Paper: Comparative study of PDF parsing tools (arXiv 2410.09871)](https://arxiv.org/html/2410.09871v2)
  Parsers across document categories. Use for: "it depends on the document type" with evidence.
- [Docs: Claude structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
  How to force schema-valid JSON. Use for: extraction stage.

## Wisdom (Communities)

- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/) and [r/Rag](https://www.reddit.com/r/Rag/)
  Practitioner threads on parsers, chunking, eval war stories. Use for: "what actually breaks in production". Mixed signal, read critically.

## Gaps

- No high-trust source yet on regulatory-document specifics (cross-references, amendments, versioning of regulations).
- Vendor bias: most parser comparisons are written by parser vendors. Prefer the arXiv papers above.
