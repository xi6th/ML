"""The data tools: dataset overview, JSONL stats and samples, and the Wikipedia title index (read-only)."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from ..tool import Args, Def, Server, ToolError, integer, P, string
from .context import Context

MAX_SAMPLE_SCAN_BYTES = 20_000_000
FIELD_CLIP = 500


def _clip(v):
    return v[:FIELD_CLIP] + "…" if isinstance(v, str) and len(v) > FIELD_CLIP else v


def data(ctx: Context) -> Server:
    data_dir = ctx.root / "data"

    def _jsonl(rel: str) -> Path:
        path = ctx.safe_path(rel)
        if data_dir not in path.parents or path.suffix != ".jsonl" or not path.is_file():
            raise ToolError("Give a .jsonl file inside the data folder, for example data/distill_qa.jsonl.")
        return path

    def dataset_overview(a: Args):
        if not data_dir.is_dir():
            raise ToolError("There is no data folder in the project.")
        out = []
        for entry in sorted(data_dir.iterdir(), key=lambda p: p.name.lower()):
            if entry.name in ("__pycache__",) or entry.name.startswith("."):
                continue
            if entry.is_dir():
                try:  # one level only: the Wikipedia folder is ~50 GB
                    n = sum(1 for _ in entry.iterdir())
                except OSError:
                    n = -1
                out.append({"name": entry.name + "/", "kind": "folder", "entries": n})
            else:
                out.append({"name": entry.name, "kind": "file", "kilobytes": round(entry.stat().st_size / 1e3, 1)})
        return out

    def jsonl_stats(a: Args):
        path = _jsonl(a.str("path"))
        rows, bad, keys = 0, 0, {}
        lengths: dict[str, list[int]] = {}
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                rows += 1
                try:
                    rec = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if not isinstance(rec, dict):
                    continue
                for k, v in rec.items():
                    keys[k] = keys.get(k, 0) + 1
                    if isinstance(v, str) and rows <= 5000:
                        lengths.setdefault(k, []).append(len(v))
        text_fields = {k: {"avg_chars": round(sum(v) / len(v)), "max_chars": max(v)} for k, v in lengths.items() if v}
        return {"file": ctx.rel(path), "records": rows, "unparseable_lines": bad, "fields": keys, "text_fields": text_fields}

    def jsonl_sample(a: Args):
        path = _jsonl(a.str("path"))
        n = a.int("count", 3)
        if path.stat().st_size <= MAX_SAMPLE_SCAN_BYTES:
            lines = [ln for ln in path.read_text("utf-8", "replace").splitlines() if ln.strip()]
            step = max(1, len(lines) // n)
            picked = lines[::step][:n]  # evenly spaced, so the sample is not just the file's start
        else:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                picked = [ln for _, ln in zip(range(n), f)]
        out = []
        for line in picked:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out.append({k: _clip(v) for k, v in rec.items()} if isinstance(rec, dict) else _clip(rec))
        return out

    def wiki_lookup(a: Args):
        db = Path(os.environ.get("WIKI_INDEX") or data_dir / "wikipedia" / "wiki_index.db")
        if not db.exists():
            raise ToolError("The Wikipedia index is not available (data/wikipedia/wiki_index.db is missing).")
        title = a.str("title").strip()
        escaped = title.replace('"', '""')
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
            try:  # FTS5 MATCH restricted to the title column is indexed; a plain WHERE title = ? is a 20 s scan
                rows = conn.execute("SELECT title, snippet FROM articles WHERE articles MATCH ?", (f'title:"{escaped}"',)).fetchall()
            finally:
                conn.close()
        except sqlite3.Error as e:
            raise ToolError(f"The Wikipedia index could not be read: {e}") from None
        for row_title, snippet in rows:
            if row_title.lower() == title.lower():
                return {"title": row_title, "snippet": (snippet or "")[:1500]}
        near = [r[0] for r in rows[:8]]
        return {"found": False, "note": f"No article is titled exactly '{title}'.", "titles_containing_it": near}

    return Server(
        name="ml-data",
        instructions="The project's datasets: what is in data/, statistics and samples of JSONL files such as the distillation Q&A pairs, and exact-title lookups in the Wikipedia index. Read-only.",
        tools=(
            Def("dataset_overview", "What is in the data folder: files with sizes and folders with entry counts (the Wikipedia folder is not scanned).", dataset_overview),
            Def("jsonl_stats", "Record count, fields, and average/maximum text lengths of a JSONL file in data/.", jsonl_stats,
                input=(P("path", string().at_least(1).describe("e.g. data/distill_qa.jsonl")),)),
            Def("jsonl_sample", "A few example records from a JSONL file in data/, evenly spaced through the file. Long fields are shortened.", jsonl_sample,
                input=(P("path", string().at_least(1)), P("count", integer().at_least(1).at_most(10).opt()))),
            Def("wiki_lookup", "Look up a Wikipedia article by its exact title in the local index. Returns the title and a snippet.", wiki_lookup, timeout=45,
                input=(P("title", string().at_least(1).at_most(200)),)),
        ),
    )
