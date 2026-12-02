"""The tools behind the agents (Daymark's `internal/ai/host.go`).

Each feature's tools are `tool.Server` values from the registry, called directly in this process.
Tools marked destructive (deletes) are never offered. A feature an agent may only read exposes just its
tools that change nothing; `read_only` mode (a safe, look-don't-touch run) removes every write except
the ones listed in `allow_writes`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .tool import Def, Server


@dataclass
class Outcome:
    """The result of one tool call."""

    ok: bool
    text: str
    write: bool = False
    max: int = 0  # the most characters to hand to the model (0 = 12,000)
    feature: str = ""
    tool: str = ""


@dataclass
class Entry:
    """One callable tool: a feature tool (`tool` set) or a virtual one with its own `run` (the guide asking a specialist)."""

    tool: Def | None = None
    feature: str = ""
    write: bool = False
    run: Callable[[dict], Outcome] | None = None


def func_def(name: str, description: str, parameters: dict) -> dict:
    """A tool as offered to the model (OpenAI function calling)."""
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


@dataclass
class Host:
    """What an agent can do: the tools offered to the model, and how to run them."""

    defs: list[dict] = field(default_factory=list)
    index: dict[str, Entry] = field(default_factory=dict)
    # Words a call for the progress line (None = describe_call). The guide words its ask_* calls itself.
    describe: Callable[[str, Any, bool], str] | None = None

    def call_tool(self, name: str, args: dict) -> Outcome:
        entry = self.index.get(name)
        if entry is None:
            return Outcome(False, f"Unknown tool: {name}. Use only the tools you were given.")
        if entry.run is not None:
            return entry.run(args)
        assert entry.tool is not None
        result = entry.tool.call(args)
        return Outcome(not result.is_error, result.text, entry.write, entry.tool.max_output, entry.feature, entry.tool.name)

    def merge(self, other: "Host") -> "Host":
        """Add another host's tools to this one (the guide keeps the memory tools next to its ask_* tools)."""
        for d in other.defs:
            name = d["function"]["name"]
            if name not in self.index:
                self.defs.append(d)
                self.index[name] = other.index[name]
        return self


class Toolbox:
    """Hands out hosts built from the features' tool servers."""

    def __init__(self, servers: dict[str, Server]):
        self.servers = servers

    def tools_for(
        self,
        write: tuple[str, ...] | list[str] = (),
        read: tuple[str, ...] | list[str] = (),
        read_only: bool = False,
        allow_writes: frozenset[str] | set[str] = frozenset(),
    ) -> Host:
        """`write` features offer all their tools, `read` features only the ones that change nothing.
        `read_only` removes every write except those in `allow_writes` ("feature__tool")."""
        host = Host()

        def add(feature: str, reads_only: bool) -> None:
            server = self.servers.get(feature)
            if server is None:
                raise KeyError(f"unknown feature {feature!r}")
            for d in server.tools:
                if d.destructive:
                    continue
                name = f"{feature}__{d.name}"
                if name in host.index:
                    continue
                if d.write and (reads_only or (read_only and name not in allow_writes)):
                    continue
                host.defs.append(func_def(name, d.description or d.name, d.schema()))
                host.index[name] = Entry(tool=d, feature=feature, write=d.write)

        for f in write:
            add(f, False)
        for f in read:
            add(f, True)
        return host
