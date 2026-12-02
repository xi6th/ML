"""Retrieval-primed generation: grounds the tiny wiki GPT (block_size=128,
so it has no room to "know" facts reliably) by looking up the most relevant
real Wikipedia snippet in data/wikipedia/wiki_index.db (see
data/wikipedia/build_search_index.py) and seeding generation with it, instead
of letting the model invent facts from a bare prompt.

The model still won't reliably *copy* a fact out of its own seed text (it's a
41M-param model with no real copying/attention-to-context mechanism to speak
of), so for "capital of X"-style questions this also tries to extract the
answer directly from the retrieved real text with a regex, rather than
trusting generation to restate it correctly.

Usage:
    python rag_sample.py --prompt "The capital city of France" --max-new-tokens 100
"""
import argparse
import re
import sqlite3
from collections import Counter

import torch

from model import GPT, GPTConfig
from tokenizer import decode, load_tokenizer

STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "is", "are", "was", "were",
    "to", "and", "or", "for", "with", "by", "as", "that", "this", "it",
}

CAPITAL_QUESTION_RE = re.compile(
    r"^(?:the\s+)?capital(?:\s+city)?\s+of\s+(.+?)\s*[.?]?$", re.IGNORECASE
)


def fts_query(prompt: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", prompt)
    terms = [w for w in words if w.lower() not in STOPWORDS] or words
    return " OR ".join(terms)


def _base_query(db_path: str, query: str, limit: int):
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT title, snippet FROM articles WHERE articles MATCH ? "
        "AND title NOT LIKE '%(disambiguation)%' "
        "AND snippet NOT LIKE '%may also refer to%' "
        "AND snippet NOT LIKE '%may refer to%' "
        "AND length(snippet) > 150 "
        "ORDER BY bm25(articles) LIMIT ?",
        (query, limit),
    ).fetchall()
    conn.close()
    return rows


def retrieve_snippet(db_path: str, prompt: str):
    rows = _base_query(db_path, fts_query(prompt), limit=1)
    return rows[0] if rows else None  # (title, snippet) or None


# One or more capitalized (incl. accented) words, e.g. "Abu Dhabi", "Asunción".
PROPER_NOUN = r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:[\s-][A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+){0,3}"
PROXIMITY_WINDOW = 120  # chars of snippet searched around each `place` occurrence
MIN_AGREEING_SOURCES = 2  # independent articles must agree before we trust it


def _find_capital_near(snippet: str, place: str):
    """Searches only the text immediately around each occurrence of `place`
    in `snippet` for a capital-naming pattern, instead of regexing the whole
    snippet — a long snippet can coincidentally mention an unrelated
    country's capital elsewhere, and anchoring to `place` avoids crediting
    that as an answer for `place`."""
    # Both patterns require the match to explicitly tie "capital" back to
    # `place` itself (not just be nearby) — a country's *national* capital,
    # not some unrelated state/region/district capital that happens to be
    # mentioned close to the country's name in the same snippet.
    copula = r"(?:is|was|has been|remains|became|,)"
    patterns = [
        re.compile(re.escape(place) + r"'s capital(?:\s+city)?,?\s+(?:is\s+)?(" + PROPER_NOUN + r")"),
        re.compile(
            r"capital(?:\s+city)?\s+of\s+" + re.escape(place) + r"[^.]{0,30}?\b"
            + copula + r"\s+(?:the\s+)?(" + PROPER_NOUN + r")"
        ),
    ]
    for m_place in re.finditer(re.escape(place), snippet):
        start = max(0, m_place.start() - PROXIMITY_WINDOW)
        end = min(len(snippet), m_place.end() + PROXIMITY_WINDOW)
        window = snippet[start:end]
        for pattern in patterns:
            m = pattern.search(window)
            if m:
                answer = m.group(1).strip()
                if answer.lower() != place.lower():
                    return answer
    return None


# No place-name tie required — only ever applied to a snippet whose title we
# already know, by exact match, is the country's own article or a dedicated
# "Capital of X" article. That source guarantee is what makes it safe to
# accept a looser pattern here: anything the article states is *its own
# subject's* capital, even worded anaphorically ("the country's capital is
# Berlin") instead of repeating the country's name.
_PERMISSIVE_PATTERNS = [
    # "the capital ... is/was Berlin" (or "remains"/"became")
    re.compile(r"capital(?:[^.]{0,60}?)\b(?:is|was|remains|became)\s+(?:the\s+)?(" + PROPER_NOUN + r")"),
    # "hosts the capital, Brasília" — apposition, no copula verb
    re.compile(r"capital,\s*(" + PROPER_NOUN + r")"),
    # "Beijing is the capital" / "Moscow, the most populous ..., is the capital" — reversed order
    re.compile(r"(" + PROPER_NOUN + r")[^.]{0,60}?\bis\s+(?:the\s+)?capital\b"),
]


def _find_capital_permissive(snippet: str):
    for pattern in _PERMISSIVE_PATTERNS:
        m = pattern.search(snippet)
        if m:
            return m.group(1).strip()
    return None


def _canonical_snippets(db_path: str, place: str):
    conn = sqlite3.connect(db_path)
    titles = [place, f"Capital of {place}", f"List of capitals of {place}"]
    rows = []
    for title in titles:
        row = conn.execute(
            "SELECT title, snippet FROM articles WHERE title = ? COLLATE NOCASE LIMIT 1", (title,)
        ).fetchone()
        if row:
            rows.append(row)
    conn.close()
    return rows


def extract_capital_answer(db_path: str, place: str):
    """For "capital of <place>" questions, first checks the country's own
    canonical article(s) directly (exact title match) with a permissive
    pattern, then falls back to scanning general search results for
    snippets that explicitly tie "capital" back to `place` by name,
    regex-extracting the proper noun from the text immediately around each
    mention. The fallback path returns (answer, source_title) only when at
    least MIN_AGREEING_SOURCES independent articles agree — this only fires
    when the corpus is unambiguous, since a wrong extraction would be worse
    than admitting the model doesn't know (and matters even more now that
    this feeds an RL reward signal: an unnoticed wrong "fact" here would
    train the model to hallucinate with confidence instead of correctly)."""
    for title, snippet in _canonical_snippets(db_path, place):
        answer = _find_capital_permissive(snippet)
        if answer and answer.lower() != place.lower():
            return answer, title

    query = f'NEAR("{place}" capital, 10)'
    rows = _base_query(db_path, query, limit=30)

    canonical_titles = {place.lower(), f"capital of {place}".lower(), f"list of capitals of {place}".lower()}
    votes = Counter()
    sources = {}
    for title, snippet in rows:
        answer = _find_capital_near(snippet, place)
        if not answer:
            continue
        # A canonical, dedicated source (the country's own article, or a
        # "Capital of X" article) is trusted on its own — these don't need
        # corroboration from unrelated town stubs the way a coincidental
        # nearby mention would.
        if title.lower() in canonical_titles:
            return answer, title
        votes[answer] += 1
        sources.setdefault(answer, title)
    if not votes:
        return None
    answer, count = votes.most_common(1)[0]
    if count < MIN_AGREEING_SOURCES:
        return None
    return answer, sources[answer]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/wiki_model_B.pt")
    parser.add_argument("--index", default="data/wikipedia/wiki_index.db")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--snippet-tokens", type=int, default=70)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config: GPTConfig = checkpoint["config"]
    tok = load_tokenizer(checkpoint["tokenizer_path"])

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.train(False)

    m = CAPITAL_QUESTION_RE.match(args.prompt.strip())
    if m:
        result = extract_capital_answer(args.index, m.group(1).strip())
        if result:
            answer, source = result
            print("Verified answer (extracted from real Wikipedia text, not model-generated):")
            print(f"  {answer}  (source article: {source!r})\n")

    hit = retrieve_snippet(args.index, args.prompt)
    if hit is None:
        print(f"(no matching article found for {args.prompt!r}; falling back to bare prompt)\n")
        seed_ids = tok.encode(args.prompt).ids
    else:
        title, snippet = hit
        snippet_ids = tok.encode(snippet).ids[: args.snippet_tokens]
        print(f"Retrieved context — {title!r} (real Wikipedia text):")
        print(decode(snippet_ids, tok))
        print()
        seed_ids = snippet_ids + tok.encode(" " + args.prompt).ids

    idx = torch.tensor([seed_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k
    )
    print("Grounded generation:")
    print(decode(out[0].tolist(), tok))


if __name__ == "__main__":
    main()
