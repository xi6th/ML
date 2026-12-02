"""A Model Context Protocol server over stdio (Daymark's `internal/tool/mcp.go`).

Newline-delimited JSON-RPC: Claude Code and other MCP clients can use the same tools the in-process
agents use. Logs go to stderr, because stdout is the protocol channel.
"""
from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import IO

from .tool import Server

PROTOCOL_DEFAULT = "2025-06-18"


def serve_stdio(srv: Server, stdin: IO[str] | None = None, stdout: IO[str] | None = None, stderr: IO[str] | None = None) -> None:
    stdin, stdout, stderr = stdin or sys.stdin, stdout or sys.stdout, stderr or sys.stderr
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="mcp-call")
    pending = []

    def send(obj: dict) -> None:
        with lock:
            stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            stdout.flush()

    def reply(req_id, result) -> None:
        send({"jsonrpc": "2.0", "id": req_id, "result": result})

    def fail(req_id, code: int, message: str) -> None:
        send({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})

    print(f"[{srv.name}] ready ({len(srv.tools)} tools)", file=stderr, flush=True)
    by_name = {t.name: t for t in srv.tools}

    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        method = req.get("method") if isinstance(req, dict) else None
        if not method:
            continue
        req_id = req.get("id")
        has_id = req_id is not None
        params = req.get("params") or {}

        if method == "initialize":
            reply(req_id, {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL_DEFAULT,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": srv.name, "version": "1.0.0"},
                "instructions": srv.instructions,
            })
        elif method == "ping":
            reply(req_id, {})
        elif method == "tools/list":
            reply(req_id, {"tools": [
                {
                    "name": t.name, "description": t.description, "inputSchema": t.schema(),
                    "annotations": {"readOnlyHint": not t.write, "destructiveHint": t.destructive,
                                    "idempotentHint": not t.write, "openWorldHint": t.open},
                }
                for t in srv.tools
            ]})
        elif method == "tools/call":
            tool = by_name.get(params.get("name", ""))
            if tool is None:
                fail(req_id, -32602, f"Unknown tool: {params.get('name')}")
                continue

            def call(tool=tool, req_id=req_id, args=params.get("arguments")) -> None:  # calls can overlap
                res = tool.call(args)
                body = {"content": [{"type": "text", "text": res.text}]}
                if res.is_error:
                    body["isError"] = True
                reply(req_id, body)

            pending.append(pool.submit(call))
        elif has_id:
            fail(req_id, -32601, f"Method not found: {method}")
        # notifications (for example notifications/initialized) need no answer

    for f in pending:  # EOF: let the calls in flight finish
        f.result()
    pool.shutdown()
