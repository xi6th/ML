"""One-time targeted fix for build_search_index.py's 700-char snippet
truncation: for well-covered countries (US, UK, Russia, Italy, etc.), the
opening paragraph is long enough that the sentence naming the capital falls
past that cutoff, so extract_capital_answer's canonical-article lookup finds
nothing even though the fact is right there in the full article. Re-scanning
and re-indexing all 6.86M articles with a longer limit would fix this but
takes ~5 minutes for no benefit outside these ~139 country articles, so
instead this does a single targeted pass: scan the extracted corpus once,
keep only text for country / "Capital of X" / "List of capitals of X"
titles, and replace just those rows in wiki_index.db with a longer snippet.

Usage:
    python rlhf/expand_canonical_snippets.py
"""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_capital_dataset import COUNTRIES  # noqa: E402

EXPANDED_CHARS = 3000


def target_titles():
    titles = set()
    for country in COUNTRIES:
        clean = country.split(" (")[0]
        titles.add(clean)
        titles.add(f"Capital of {clean}")
        titles.add(f"List of capitals of {clean}")
    return titles


def main():
    extracted_dir = Path(__file__).resolve().parent.parent / "transformer-from-scratch" / "data" / "wikipedia" / "extracted"
    db_path = Path(__file__).resolve().parent.parent / "transformer-from-scratch" / "data" / "wikipedia" / "wiki_index.db"
    wanted = target_titles()

    found = {}
    for title, snippet in _iter_full(extracted_dir):
        if title in wanted and title not in found:
            found[title] = snippet
            if len(found) == len(wanted):
                break
    print(f"found {len(found)}/{len(wanted)} target articles")

    conn = sqlite3.connect(str(db_path))
    for title, snippet in found.items():
        conn.execute("DELETE FROM articles WHERE title = ?", (title,))
        conn.execute("INSERT INTO articles(title, snippet) VALUES (?, ?)", (title, snippet))
    conn.commit()
    conn.close()
    print(f"updated {len(found)} rows in {db_path}")


def _iter_full(extracted_dir: Path):
    """Same parsing as build_search_index.iter_articles but keeping
    EXPANDED_CHARS of the opening paragraph instead of SNIPPET_CHARS."""
    import json

    for path in extracted_dir.glob("**/wiki_*"):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError:
                    continue
                title = doc.get("title", "").strip()
                text = doc.get("text", "")
                if not title or len(text) < 50:
                    continue
                para = text.strip().split("\n\n", 1)[0][:EXPANDED_CHARS].strip()
                yield title, para


if __name__ == "__main__":
    main()
