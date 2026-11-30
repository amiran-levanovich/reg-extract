"""reg-extract lab: run pipeline stages on data/gdpr.pdf and look at the results.

Usage (from the project folder):
  uv run lab.py page 16                 raw pypdf text of one page (1-based)
  uv run lab.py page 16 --clean         same page after cleaning
  uv run lab.py chunk fixed --size 400 --find "72 hours"
  uv run lab.py chunk structure --find "72 hours"
  uv run lab.py search "right to be forgotten" --method vector
  uv run lab.py eval --method hybrid --k 5      recall@k on the labelled query set
  uv run lab.py extract "personal data breach notification" [--k 15] [--strict]
  uv run lab.py validate                        deterministic checks on the last extraction
  uv run lab.py score                           precision/recall vs ground_truth.json
  uv run lab.py selftest
"""
import argparse
import re
import statistics
from functools import cache
from typing import Literal

from pydantic import BaseModel, Field
from pypdf import PdfReader

PDF = "data/gdpr.pdf"
HEADER = re.compile(r"\d+\.\d+\.\d{4} L 119/\d+ Official Journal of the European Union EN\s*")
SPLIT_MARK = "HAVE ADOPTED THIS REGULATION"


@cache
def raw_pages() -> list[str]:
    return [p.extract_text() for p in PdfReader(PDF).pages]


def clean(text: str) -> str:
    text = HEADER.sub(" ", text)                      # repeated page header/footer
    text = re.sub(r"[ \t]+", " ", text)               # runs of spaces
    return re.sub(r" ?\n ?", "\n", text).strip()


def full_text() -> str:
    return clean("\n".join(raw_pages()))


# --- chunking -------------------------------------------------------------

def chunk_fixed(text: str, size: int, overlap: int) -> list[tuple[str, str]]:
    """Blind split every `size` characters. No idea where articles start."""
    step = max(1, size - overlap)
    return [("?", text[i:i + size]) for i in range(0, len(text), step)]


def chunk_structure(text: str) -> list[tuple[str, str]]:
    """Split on the regulation's own structure: recitals, then article paragraphs."""
    preamble, _, body = text.partition(SPLIT_MARK)
    chunks = []
    nxt = 1  # footnotes also look like "(1) OJ C ...", so only accept the next recital number in sequence
    for m in re.finditer(r"\n\((\d+)\) (.*?)(?=\n\(\d+\) |\Z)", preamble.partition("Whereas:")[2], re.S):
        if int(m[1]) == nxt:
            chunks.append((f"Recital {m[1]}", m[2].strip()))
            nxt += 1
        elif chunks:  # footnote text: glue to previous recital rather than drop it
            label, prev = chunks[-1]
            chunks[-1] = (label, f"{prev}\n({m[1]}) {m[2].strip()}")
    parts = re.split(r"\nArticle (\d+)\n", body)  # [junk, num, text, num, text, ...]
    for num, art in zip(parts[1::2], parts[2::2]):
        paras = re.split(r"\n(?=\d+\. )", art)
        if len(paras) == 1:
            chunks.append((f"Article {num}", art.strip()))
            continue
        title = paras[0].strip()  # article heading, kept as context in each paragraph chunk
        for p in paras[1:]:
            n = p.split(".", 1)[0]
            chunks.append((f"Article {num}({n})", f"[{title}] {p.strip()}"))
    return chunks


# --- retrieval ------------------------------------------------------------

EMB_MODEL = "BAAI/bge-small-en-v1.5"
EMB_CACHE = "data/embeddings.npy"

# Labelled test set: query -> the chunk that must be retrieved. Used for recall@k.
TESTSET = [
    ("deadline to notify the supervisory authority of a personal data breach", "Article 33(1)"),
    ("processor must inform the controller about a breach", "Article 33(2)"),
    ("when must data subjects be told about a breach", "Article 34(1)"),
    ("right to be forgotten", "Article 17(1)"),
    ("maximum fine 20 000 000 EUR or 4 % of annual turnover", "Article 83(5)"),
    ("age at which a child can consent to online services", "Article 8(1)"),
    ("when is a data protection officer required", "Article 37(1)"),
    ("when is an impact assessment needed for risky processing", "Article 35(1)"),
    ("receive my data in a machine-readable format and move it to another provider", "Article 20(1)"),
    ("keep a record of processing activities", "Article 30(1)"),
    ("Article 25", "Article 25(1)"),
    ("legal grounds that make processing lawful", "Article 6(1)"),
    ("transfer to a third country based on an adequacy decision", "Article 45(1)"),
    ("right of access by the data subject", "Article 15(1)"),
]


@cache
def chunks() -> list[tuple[str, str]]:
    return chunk_structure(full_text())


def doc(label: str, text: str) -> str:
    return f"{label} {text}"  # index the label too, so "Article 25" is findable by keyword


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


@cache
def bm25_index():
    docs = [tokens(doc(*c)) for c in chunks()]
    df: dict[str, int] = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    return docs, df, sum(map(len, docs)) / len(docs)


def bm25_scores(query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
    import math
    docs, df, avg = bm25_index()
    n = len(docs)
    scores = []
    for d in docs:
        s = 0.0
        for t in set(tokens(query)):
            tf = d.count(t)
            if tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))       # rare word = high weight
                s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))  # repeats saturate, long docs penalised
        scores.append(s)
    return scores


@cache
def embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMB_MODEL)


@cache
def chunk_vectors():
    import os
    import numpy as np
    if os.path.exists(EMB_CACHE):
        v = np.load(EMB_CACHE)
        if len(v) == len(chunks()):
            return v
    v = np.array(list(embedder().embed([doc(*c) for c in chunks()])))
    np.save(EMB_CACHE, v)
    return v


def vector_scores(query: str) -> list[float]:
    import numpy as np
    q = np.array(list(embedder().query_embed(query)))[0]
    return list(chunk_vectors() @ q)  # bge vectors are normalised, so dot product = cosine similarity


def rank(scores) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def search(query: str, method: str) -> list[int]:
    """Chunk indices, best first."""
    if method == "bm25":
        return rank(bm25_scores(query))
    if method == "vector":
        return rank(vector_scores(query))
    # hybrid: reciprocal rank fusion. Each list votes 1/(60 + position); agreement wins.
    fused = [0.0] * len(chunks())
    for r in (rank(bm25_scores(query)), rank(vector_scores(query))):
        for pos, i in enumerate(r):
            fused[i] += 1 / (60 + pos)
    return rank(fused)


# --- extraction -----------------------------------------------------------

LAST_RUN = "data/last_extraction.json"


class Obligation(BaseModel):
    article: str = Field(description="Label of the chunk the obligation comes from, e.g. 'Article 33(1)'")
    addressee: Literal["controller", "processor", "supervisory_authority", "member_state", "other"]
    action: str = Field(description="What must be done, in a short plain phrase")
    deadline: str | None = Field(description="Time limit as stated in the text, or null if the text states none")
    condition: str | None = Field(description="Exception or condition ('unless ...'), or null")
    source_quote: str = Field(description="Verbatim span copied from the chunk that supports this obligation")


class StrictObligation(Obligation):
    deadline: str = Field(description="Time limit for the obligation")  # no null allowed: experiment


class Extraction(BaseModel):
    obligations: list[Obligation]


class StrictExtraction(BaseModel):
    obligations: list[StrictObligation]


PROMPT = """Extract every legal obligation ("shall" / "must") from the chunks below.
Rules:
- Use only the text in the chunks. Do not use outside knowledge.
- article = the label of the chunk the obligation comes from.
- source_quote = copy a span verbatim from that chunk, character for character.
- Recitals ("should") are explanations, not obligations.

{chunks}"""


def call_claude(prompt: str, schema: dict, model: str) -> dict:
    import json
    import subprocess
    out = subprocess.run(
        ["claude", "-p", prompt, "--model", model, "--output-format", "json", "--tools", "",
         "--no-session-persistence", "--json-schema", json.dumps(schema)],
        capture_output=True, text=True, timeout=300,
    )
    resp = json.loads(out.stdout)
    if resp.get("is_error") or resp.get("structured_output") is None:
        raise SystemExit(f"claude failed: {resp.get('result') or out.stderr[:500]}")
    return resp["structured_output"]


def extract(query: str, method: str, k: int, model: str, strict: bool) -> Extraction:
    import json
    picked = [chunks()[i] for i in search(query, method)[:k]]
    body = "\n\n".join(f'<chunk label="{l}">\n{t}\n</chunk>' for l, t in picked)
    model_cls = StrictExtraction if strict else Extraction
    print(f"retrieved: {', '.join(l for l, _ in picked)}\ncalling claude ({model})…\n")
    raw = call_claude(PROMPT.format(chunks=body), model_cls.model_json_schema(), model)
    result = model_cls.model_validate(raw)  # Pydantic: the schema check, layer 1 of validation
    with open(LAST_RUN, "w") as f:
        json.dump({"query": query, "retrieved": [l for l, _ in picked], **result.model_dump()}, f, indent=2)
    return result


# --- validation & evaluation ----------------------------------------------

def norm(s: str) -> str:
    s = s.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    return " ".join(s.split()).lower()


def load_run() -> dict:
    import json
    with open(LAST_RUN) as f:
        return json.load(f)


def check(o: dict, by_label: dict[str, str]) -> list[str]:
    """Deterministic checks on one extracted item. Returns problems; empty = passed."""
    problems = []
    src = by_label.get(o["article"])
    if src is None:
        return [f"article label {o['article']!r} does not exist in the document"]
    q = norm(o["source_quote"])
    if q not in norm(src):
        elsewhere = [l for l, t in by_label.items() if q in norm(t)]
        problems.append(f"quote is from {elsewhere[0]}, not {o['article']}" if elsewhere else "quote not found in source")
    for num in re.findall(r"\d+", o["deadline"] or ""):
        if num not in src:
            problems.append(f"deadline number {num} not in source chunk (invented?)")
        elif num not in o["source_quote"]:
            problems.append(f"quote does not cover deadline number {num}")
    return problems


def validate() -> None:
    run, by_label = load_run(), dict(chunks())
    Extraction.model_validate({"obligations": run["obligations"]})  # layer 1: schema
    print(f"query: {run['query']}\nretrieved: {', '.join(run['retrieved'])}\n")
    failed = 0
    for o in run["obligations"]:
        problems = check(o, by_label)
        failed += bool(problems)
        print(f"{'FAIL' if problems else 'ok  '}  {o['article']:<14} {o['action'][:60]}")
        for p in problems:
            print(f"        ↳ {p}")
    n = len(run["obligations"])
    print(f"\n{n - failed}/{n} items pass all checks" if n else "\n0 items extracted: check the retrieved list")


def matches(o: dict, g: dict) -> bool:
    text = norm(o["action"] + " " + o["source_quote"])
    return o["article"] == g["article"] and o["addressee"] == g["addressee"] and any(k in text for k in g["keywords"])


def score() -> None:
    import json
    run = load_run()
    with open("ground_truth.json") as f:
        gt = json.load(f)
    if run["query"] != gt["query"]:
        raise SystemExit(f"last run was for {run['query']!r}; ground truth is for {gt['query']!r}. Re-run extract.")
    got, used, tp, deadline_ok = run["obligations"], set(), 0, 0
    for g in gt["obligations"]:
        j = next((j for j, o in enumerate(got) if j not in used and matches(o, g)), None)
        if j is None:
            print(f"MISSED   {g['article']:<14} {g['keywords'][0]}")
            continue
        used.add(j); tp += 1
        d = got[j]["deadline"]
        ok = (d is None) if g["deadline"] is None else (d is not None and g["deadline"] in d.lower())
        deadline_ok += ok
        print(f"found    {g['article']:<14} {g['keywords'][0]:<14} deadline {'ok' if ok else f'WRONG ({d!r})'}")
    for j, o in enumerate(got):
        if j not in used:
            print(f"EXTRA    {o['article']:<14} {o['action'][:60]}")
    p = tp / len(got) if got else 0.0
    r = tp / len(gt["obligations"])
    print(f"\nprecision {tp}/{len(got)} = {p:.0%} · recall {tp}/{len(gt['obligations'])} = {r:.0%}"
          f" · deadline field correct on {deadline_ok}/{tp} found")


# --- CLI ------------------------------------------------------------------

def show_page(n: int, do_clean: bool) -> None:
    text = raw_pages()[n - 1]
    print(clean(text) if do_clean else text)


def show_chunks(chunks: list[tuple[str, str]], find: str | None) -> None:
    sizes = [len(c) for _, c in chunks]
    print(f"{len(chunks)} chunks · size min {min(sizes)} / median {int(statistics.median(sizes))} / max {max(sizes)} chars")
    if not find:
        return
    norm = lambda s: re.sub(r"\s+", " ", s)
    hits = [(label, c) for label, c in chunks if find.lower() in norm(c).lower()]
    print(f"{len(hits)} chunks contain {find!r}\n")
    for label, c in hits:
        print(f"── {label} ── ({len(c)} chars)\n{c}\n")


def show_search(query: str, method: str, k: int) -> None:
    for pos, i in enumerate(search(query, method)[:k], 1):
        label, text = chunks()[i]
        flat = " ".join(text.split())
        print(f"{pos}. {label:<16} {flat[:110]}…")


def eval_retrieval(method: str, k: int) -> None:
    hits = 0
    for query, want in TESTSET:
        r = [chunks()[i][0] for i in search(query, method)]
        pos = r.index(want) + 1
        ok = pos <= k
        hits += ok
        print(f"{'HIT ' if ok else 'MISS'} rank {pos:>3}  {want:<14} ← {query}")
    print(f"\nrecall@{k} ({method}) = {hits}/{len(TESTSET)} = {hits / len(TESTSET):.0%}")


def selftest() -> None:
    chunks = chunk_structure(full_text())
    labels = [l for l, _ in chunks]
    assert sum(l.startswith("Recital") for l in labels) == 173, "GDPR has 173 recitals"
    assert len({l.split("(")[0] for l in labels if l.startswith("Article")}) == 99, "GDPR has 99 articles"
    art33 = dict(chunks)["Article 33(1)"]
    assert "72 hours" in art33 and not HEADER.search(full_text())
    assert all(want in labels for _, want in TESTSET), "every test-set label exists"
    assert bm25_scores("zzzz") == [0.0] * len(chunks), "unknown word scores zero"
    assert search("Article 33", "bm25")[0] in [labels.index(l) for l in labels if l.startswith("Article 33")]
    by_label = dict(chunks)
    good = {"article": "Article 33(2)", "addressee": "processor", "action": "notify the controller", "deadline": "without undue delay",
            "condition": None, "source_quote": "The processor shall notify the controller\n without undue delay"}
    assert check(good, by_label) == [], "whitespace differences must not fail grounding"
    assert check({**good, "deadline": "within 48 hours"}, by_label) == ["deadline number 48 not in source chunk (invented?)"]
    assert check({**good, "article": "Article 34(1)"}, by_label)[0].startswith("quote is from Article 33(2)")
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("page"); p.add_argument("n", type=int); p.add_argument("--clean", action="store_true")
    c = sub.add_parser("chunk"); c.add_argument("strategy", choices=["fixed", "structure"])
    c.add_argument("--size", type=int, default=400); c.add_argument("--overlap", type=int, default=0)
    c.add_argument("--find")
    s = sub.add_parser("search"); s.add_argument("query")
    e = sub.add_parser("eval")
    for x in (s, e):
        x.add_argument("--method", choices=["bm25", "vector", "hybrid"], default="hybrid")
        x.add_argument("--k", type=int, default=5)
    x = sub.add_parser("extract"); x.add_argument("query")
    x.add_argument("--method", choices=["bm25", "vector", "hybrid"], default="hybrid")
    x.add_argument("--k", type=int, default=5); x.add_argument("--model", default="haiku")
    x.add_argument("--strict", action="store_true", help="deadline may not be null")
    sub.add_parser("validate"); sub.add_parser("score")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "validate":
        return validate()
    if a.cmd == "score":
        return score()
    if a.cmd == "extract":
        for o in extract(a.query, a.method, a.k, a.model, a.strict).obligations:
            print(f"── {o.article} · {o.addressee}\n  action:    {o.action}\n  deadline:  {o.deadline}\n"
                  f"  condition: {o.condition}\n  quote:     \"{o.source_quote}\"\n")
        return print(f"saved to {LAST_RUN}")
    if a.cmd == "search":
        return show_search(a.query, a.method, a.k)
    if a.cmd == "eval":
        return eval_retrieval(a.method, a.k)
    if a.cmd == "page":
        show_page(a.n, a.clean)
    elif a.cmd == "chunk":
        text = full_text()
        show_chunks(chunk_fixed(text, a.size, a.overlap) if a.strategy == "fixed" else chunk_structure(text), a.find)
    else:
        selftest()


if __name__ == "__main__":
    main()
