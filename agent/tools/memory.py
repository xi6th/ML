"""The memory tools: facts, preferences and open threads shared by every agent (Daymark's `daymark-memory`).

Stored as one JSON file under the agent state directory. `delete_memory` is destructive, so the agents
never see it and the MCP server leaves it out unless AGENT_MCP_ALLOW_DELETE=1.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone

from ..tool import Args, Def, Server, ToolError, P, choice, string
from .context import Context

KINDS = ("fact", "preference", "thread")
MAX_ENTRIES = 200
_LOCK = threading.Lock()


class MemoryStore:
    def __init__(self, ctx: Context):
        self.path = ctx.state_dir / "memory.json"

    def load(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text("utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def save(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=1, ensure_ascii=False), "utf-8")
        os.replace(tmp, self.path)  # atomic: a crash never leaves half a file

    def lines(self, limit: int = 12) -> list[str]:
        """The newest memories as one-liners, for the system prompt."""
        return [f"[{m.get('kind', 'fact')}] {m.get('text', '')}" for m in self.load()[-limit:]]


def memory(ctx: Context) -> Server:
    store = MemoryStore(ctx)

    def remember(a: Args):
        text = a.str("text").strip()
        with _LOCK:
            items = store.load()
            if any(m.get("text", "").lower() == text.lower() for m in items):
                return "Already remembered."
            if len(items) >= MAX_ENTRIES:
                raise ToolError(f"Memory is full ({MAX_ENTRIES} entries). Update an existing memory instead.")
            entry = {"id": uuid.uuid4().hex[:8], "kind": a.str("kind", "fact"), "text": text,
                     "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")}
            items.append(entry)
            store.save(items)
        return {"remembered": entry}

    def list_memories(a: Args):
        items = store.load()
        kind = a.str("kind")
        return [m for m in items if not kind or m.get("kind") == kind] or "Nothing is remembered yet."

    def delete_memory(a: Args):
        with _LOCK:
            items = store.load()
            kept = [m for m in items if m.get("id") != a.str("id")]
            if len(kept) == len(items):
                raise ToolError(f"No memory has the id {a.str('id')}.")
            store.save(kept)
        return "Deleted."

    return Server(
        name="ml-memory",
        instructions="Shared long-term memory for the project's agents: facts about the user and the project, preferences, and open threads (written as current state plus next step).",
        tools=(
            Def("list_memories", "Everything remembered, oldest first. Optionally only one kind.", list_memories, input=(P("kind", choice(*KINDS).opt()),)),
            Def("remember", "Save one durable fact, preference or open thread. Keep it short and self-contained.", remember, write=True,
                input=(P("text", string().at_least(3).at_most(500)), P("kind", choice(*KINDS).opt()))),
            Def("delete_memory", "Delete a memory by id.", delete_memory, write=True, destructive=True, input=(P("id", string().at_least(1)),)),
        ),
    )
