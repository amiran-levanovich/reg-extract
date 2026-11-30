# reg-extract

A study project on **structured extraction from regulatory documents**: pull legal obligations out of the GDPR and **prove each one against the source text**. It isn't production software. It's a lab for running experiments and seeing where each pipeline stage breaks.

```
Parse → Chunk → Index → Retrieve → Extract → Validate
pypdf   article/  BM25 +   hybrid    Claude +   grounding checks +
+clean  paragraph  vectors  (RRF)     Pydantic   ground-truth scoring
```

> **How it was built:** I wrote the code with [Claude Code](https://claude.com/claude-code) as an AI pair. My part was designing the experiments, running them, labelling the test and ground-truth sets, and interpreting the results below. The `lessons/` folder holds the study notes from the process.

## Findings

### Parsing and chunking
- pypdf output carries the page footer (`4.5.2016 L 119/16 Official Journal…`) into the middle of sentences. It's fixed with one cleaning rule specific to this publisher.
- **Fixed-size chunks (400 chars) cut Article 33 so that its chunk starts at `e, not later than 72 hours`.** The words "the controller shall" ended up in the previous chunk, so this chunk states a deadline without saying who it applies to. Splitting on the regulation's structure (article → paragraph, with the article title as context) fixes that.
- The parser is tested with **structural invariants**: 99 articles, 173 recitals. The first recital count came out as 191 because footnotes are formatted like recitals. The invariant caught that.

### Retrieval: recall@k on 14 labelled queries

| Method | @1 | @5 | @10 | @20 |
|---|---|---|---|---|
| BM25 | 36% | 71% | 79% | 100% |
| Vector (`bge-small-en-v1.5`, local) | 43% | **86%** | 86% | 100% |
| Hybrid (reciprocal rank fusion) | **50%** | 79% | **93%** | 100% |

With 14 queries, one query is worth 7 points, so these differences are **not conclusive** (margin of error ≈ ±19 points). The misses taught more than the scores:
- The query `"Article 25"` loses under BM25 to `"…with effect from 25 May 2018"`. Exact references should be **metadata lookups**, not searches.
- For "when is a DPO required", the right article was retrieved but the wrong paragraph. Whether that counts as a miss is a **test-set design decision**.

### Extraction: Claude (Haiku) with JSON-schema structured output, validated by Pydantic
- Retrieval also returned recitals ("should"), and one rule in the prompt kept them from being extracted as obligations.
- **Making `deadline` non-nullable** (`--strict`) produced filler where a null belonged ("No separate deadline; content requirement…") plus one wrong deadline. Schema rules that came out of this: enums for closed sets, explicit null, a source quote on every item, and business rules written into the field descriptions.
- Granularity drifts between runs: the Article 33(3)(a)–(d) list came back as 1 item in one run and 4 in another.

### Validation and evaluation: three layers, each caught something different
1. **Deterministic checks** (`validate`, run on every item): the label exists, the quote appears in the cited chunk (whitespace-normalised), and numbers in the deadline appear in the quote. They caught a quote that stops at a PDF line break before "72 hours", and invented labels like `Article 33(3)(a)`.
2. **Ground truth** (`score`, 10 hand-labelled obligations from Articles 33–34): one run at k=5 scored precision 100% and recall 40%. 3 of the misses came from retrieval (those chunks were never retrieved) and 3 from granularity. It also caught a deadline that had a real quote but the wrong meaning, which the deterministic checks passed.
3. **Error analysis over headline numbers:** at k=15, precision fell to 43%, but most "errors" were label format, duplicates, and Article 19 obligations that are real but outside the ground truth's scope.

## Study notes (rendered)

1. [The pipeline map](https://amiran-levanovich.github.io/reg-extract/lessons/0001-the-pipeline-map.html)
2. [Parsing and chunking](https://amiran-levanovich.github.io/reg-extract/lessons/0002-parsing-and-chunking.html)
3. [Retrieval](https://amiran-levanovich.github.io/reg-extract/lessons/0003-retrieval.html)
4. [Extraction](https://amiran-levanovich.github.io/reg-extract/lessons/0004-extraction.html)
5. [Evaluation and testing](https://amiran-levanovich.github.io/reg-extract/lessons/0005-evaluation-and-testing.html)

Reference: [glossary](https://amiran-levanovich.github.io/reg-extract/reference/glossary.html) · [pipeline sheet](https://amiran-levanovich.github.io/reg-extract/reference/pipeline.html) · [tool choices](https://amiran-levanovich.github.io/reg-extract/reference/tool-choices.html)

## Run it

Requires [uv](https://docs.astral.sh/uv/). The extraction steps also need the [Claude Code](https://claude.com/claude-code) CLI, logged in. They call `claude -p`, so no API key is needed.

```sh
curl -L --create-dirs -o data/gdpr.pdf https://www.legislation.gov.uk/eur/2016/679/pdfs/eur_20160679_adopted_en.pdf
uv run lab.py selftest
uv run lab.py chunk fixed --size 400 --find "72 hours"
uv run lab.py chunk structure --find "72 hours"
uv run lab.py eval --method hybrid --k 5
uv run lab.py extract "personal data breach notification"
uv run lab.py validate
uv run lab.py score
```

All commands are listed at the top of `lab.py`. LLM output varies between runs, so your extraction numbers will differ.

## Layout

| Path | What |
|---|---|
| `lab.py` | The whole pipeline plus CLI, with assert-based self-tests |
| `ground_truth.json` | Hand-labelled obligations for scoring |
| `lessons/` | Study notes, one per stage, with quizzes (open the HTML in a browser) |
| `reference/` | Glossary, pipeline sheet, tool-choice trade-offs |
| `RESOURCES.md` | Sources: Anthropic's Contextual Retrieval, ExtractBench, papers comparing PDF parsers |

## Limitations

- One document, 14 retrieval queries, 10 ground-truth items: enough to show the failure modes, far too few to rank methods.
- The cleaning and chunking rules are specific to this publisher's format.
- The test-set and ground-truth labels are my own reading of GDPR.
