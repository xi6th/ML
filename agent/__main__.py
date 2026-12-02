"""Command line for the agent layer (Daymark's `cmd/daymark-mcp`, plus a way to ask the agents directly).

    python -m agent serve runs                      stdio MCP server for one feature's tools
    python -m agent call runs list_checkpoints '{}' run one tool and print its result
    python -m agent list                            the features and their tools
    python -m agent ask "How did the distillation run go?" [--agent runs] [--read-only]

The model comes from AGENT_BASE_URL / AGENT_MODEL / AGENT_API_KEY (see client.py); default is a local Ollama.
Delete tools are left out of `serve` and `call` unless AGENT_MCP_ALLOW_DELETE=1.
"""
from __future__ import annotations

import json
import os
import sys

from .tools import Context, registry


def _usage() -> int:
    print(__doc__, file=sys.stderr)
    return 2


def main(argv: list[str]) -> int:
    if not argv:
        return _usage()
    cmd, rest = argv[0], argv[1:]
    servers = registry(Context.default())
    if os.environ.get("AGENT_MCP_ALLOW_DELETE") != "1":  # the in-process agents never get delete tools; MCP clients do not either unless asked
        servers = {k: v.without_destructive() for k, v in servers.items()}

    def feature(i: int):
        if i >= len(rest):
            print("name a feature: " + ", ".join(servers), file=sys.stderr)
            raise SystemExit(2)
        if rest[i] not in servers:
            print(f"unknown feature {rest[i]}", file=sys.stderr)
            raise SystemExit(2)
        return servers[rest[i]]

    if cmd == "list":
        for name in servers:  # the active profile's features (AGENT_PROFILE), in registry order
            print(f"{name:<13} {' '.join(t.name for t in servers[name].tools)}")
        return 0
    if cmd == "serve":
        from .mcp import serve_stdio

        serve_stdio(feature(0))
        return 0
    if cmd == "call":
        srv = feature(0)
        if len(rest) < 2:
            print("name a tool", file=sys.stderr)
            return 2
        tool = srv.find(rest[1])
        if tool is None:
            print(f"unknown tool {rest[1]}", file=sys.stderr)
            return 2
        try:
            args = json.loads(rest[2]) if len(rest) > 2 else {}
        except ValueError as e:
            print(f"arguments are not valid JSON: {e}", file=sys.stderr)
            return 2
        res = tool.call(args)
        print(res.text)
        return 3 if res.is_error else 0
    if cmd == "ask":
        return _ask(rest)
    return _usage()


def _ask(rest: list[str]) -> int:
    from .client import ChatClient
    from .runtime import Callbacks, agent_label, run_agent

    agent, read_only, words = "auto", False, []
    it = iter(rest)
    for w in it:
        if w == "--agent":
            agent = next(it, "auto")
        elif w == "--read-only":
            read_only = True
        else:
            words.append(w)
    question = " ".join(words).strip()
    if not question:
        return _usage()
    client = ChatClient()
    print(f"[model {client.model} at {client.base_url}]", file=sys.stderr)
    cb = Callbacks(
        on_agent=lambda a: print(f"[{agent_label(a)}]", file=sys.stderr),
        on_working=lambda text: print(f"  … {text}", file=sys.stderr),
        on_discard=lambda: print("\r", end="", file=sys.stderr),
    )
    from .types import TurnError

    try:
        out = run_agent(client.turn, [{"role": "user", "content": question}], agent=agent, read_only=read_only, cb=cb)
    except TurnError as e:
        print(f"Could not reach the model: {e}\nIs Ollama running (ollama serve) and the model pulled?", file=sys.stderr)
        return 1
    if out.result.error:
        print(f"The model returned an error ({out.result.error}): {out.result.detail}", file=sys.stderr)
        return 1
    print(out.result.reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
