"""The project tools: list, read and search the source files (read-only, sandboxed by Context.safe_path)."""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

from ..tool import Args, Def, Server, ToolError, integer, P, string
from .context import Context

MAX_READ_BYTES = 256_000
MAX_SEARCH_FILE_BYTES = 1_000_000
TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".jsonl", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".sh", ".log", ".csv", ".html"}


def _is_text(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return b"\0" not in f.read(2048)
    except OSError:
        return False


def project(ctx: Context) -> Server:
    def list_files(a: Args):
        base = ctx.safe_path(a.str("path", "."))
        if not base.is_dir():
            raise ToolError(f"{ctx.rel(base) or '.'} is a file, not a folder. Use project__read_file.")
        depth = a.int("depth", 1)
        out: list[dict] = []

        def walk(folder: Path, level: int) -> None:
            for child in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if ctx.is_denied(child):
                    continue
                if len(out) >= 300:
                    return
                st = child.stat()
                item = {"path": ctx.rel(child) + ("/" if child.is_dir() else ""), "modified": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")}
                if child.is_file():
                    item["bytes"] = st.st_size
                out.append(item)
                if child.is_dir() and level < depth:
                    walk(child, level + 1)

        walk(base, 1)
        note = " (list cut at 300 entries; ask for a narrower folder)" if len(out) >= 300 else ""
        return {"folder": ctx.rel(base) or ".", "entries": out, "note": note.strip()}

    def read_file(a: Args):
        path = ctx.safe_path(a.str("path"))
        if not path.is_file():
            raise ToolError(f"{ctx.rel(path)} is a folder. Use project__list_files.")
        if not _is_text(path):
            raise ToolError(f"{ctx.rel(path)} is a binary file.")
        start, count = a.int("start_line", 1), a.int("max_lines", 200)
        lines = path.read_bytes()[:MAX_READ_BYTES].decode("utf-8", "replace").splitlines()
        window = lines[start - 1 : start - 1 + count]
        if not window:
            raise ToolError(f"{ctx.rel(path)} has {len(lines)} lines; there is nothing at line {start}.")
        body = "\n".join(f"{start + i:>5}  {line[:400]}" for i, line in enumerate(window))
        more = f"\n[Showing lines {start}-{start + len(window) - 1} of {len(lines)}.]" if len(lines) > len(window) else ""
        return f"{ctx.rel(path)}\n{body}{more}"

    def search_code(a: Args):
        try:
            rx = re.compile(a.str("pattern"), re.I)
        except re.error as e:
            raise ToolError(f"The pattern is not a valid regular expression: {e}") from None
        base = ctx.safe_path(a.str("path", "."))
        suffix = a.str("extension", ".py")
        if not suffix.startswith("."):
            suffix = "." + suffix
        limit = a.int("max_results", 30)
        hits: list[str] = []
        files = [base] if base.is_file() else sorted(base.rglob(f"*{suffix}"))
        for f in files:
            if len(hits) >= limit:
                break
            if ctx.is_denied(f) or not f.is_file() or f.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                if f.stat().st_size > MAX_SEARCH_FILE_BYTES or not _is_text(f):
                    continue
                for n, line in enumerate(f.read_text("utf-8", "replace").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{ctx.rel(f)}:{n}: {line.strip()[:200]}")
                        if len(hits) >= limit:
                            break
            except OSError:
                continue
        return "\n".join(hits) if hits else "No matches."

    return Server(
        name="ml-project",
        instructions="The Machine Learning project's files: list folders, read a file in a window of lines, and search the code. Read-only. Secrets, environments, binaries and the Wikipedia dump are not available.",
        tools=(
            Def("list_files", "List a folder of the project (default: the root), folders first. Use depth 2 or 3 to see inside subfolders.", list_files,
                input=(P("path", string().describe("Folder, relative to the project root").opt()), P("depth", integer().at_least(1).at_most(3).opt()))),
            Def("read_file", "Read a text file with line numbers, 200 lines at a time. Use start_line to continue.", read_file,
                input=(P("path", string().at_least(1).describe("File, relative to the project root")), P("start_line", integer().at_least(1).opt()), P("max_lines", integer().at_least(1).at_most(400).opt()))),
            Def("search_code", "Search file contents with a regular expression (case-insensitive). Returns path:line: text.", search_code,
                input=(P("pattern", string().at_least(1).describe("Regular expression")), P("path", string().describe("Folder or file to search in").opt()),
                       P("extension", string().describe("File extension, default .py").opt()), P("max_results", integer().at_least(1).at_most(100).opt()))),
        ),
    )
