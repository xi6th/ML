"""A streaming chat-completions client for any OpenAI-compatible endpoint (Daymark's `internal/ai/client.go`).

Defaults to a local Ollama server, which serves this API at /v1. Point it elsewhere with the environment:

    AGENT_BASE_URL   default http://127.0.0.1:11434/v1   (Azure, OpenAI, vLLM, LM Studio... all speak this)
    AGENT_MODEL      default qwen3:8b
    AGENT_API_KEY    optional bearer token
    AGENT_TIMEOUT    seconds to wait for the next bytes from the server, default 300
    AGENT_TEMPERATURE default 0.2 (low: tool calls should be steady)

Standard library only, so the agent adds no dependencies to the project.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Callable

from .types import ToolCall, TurnError, TurnResult


class ChatClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        temperature: float | None = None,
    ):
        self.base_url = (base_url or os.environ.get("AGENT_BASE_URL") or "http://127.0.0.1:11434/v1").rstrip("/")
        self.model = model or os.environ.get("AGENT_MODEL") or "qwen3:8b"
        self.api_key = api_key if api_key is not None else os.environ.get("AGENT_API_KEY", "")
        self.timeout = timeout or float(os.environ.get("AGENT_TIMEOUT") or 300)
        self.temperature = temperature if temperature is not None else float(os.environ.get("AGENT_TEMPERATURE") or 0.2)
        # Set by the caller: polled while a reply streams, so a stopped or abandoned run closes the connection
        # and the model server stops generating (a one-slot local server would otherwise finish it first).
        self.should_stop: Callable[[], bool] | None = None

    def turn(self, messages: list, tools: list, on_delta: Callable[[str], None] | None = None) -> TurnResult:
        """Run one model turn. Raises TurnError for failures worth retrying; returns a non-200 status for the rest."""
        body: dict = {"model": self.model, "messages": messages, "stream": True, "temperature": self.temperature}
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)  # noqa: S310 - the URL is operator configuration
        except urllib.error.HTTPError as e:
            detail = _error_text(e)
            if e.code >= 500 or e.code == 408:
                raise TurnError(f"HTTP {e.code}: {detail}") from e
            return TurnResult(status=e.code, detail=detail)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            raise TurnError(f"cannot reach {self.base_url}: {e}") from e

        content: list[str] = []
        calls: dict[int, dict] = {}
        finish = ""
        try:
            with resp:
                for raw in resp:
                    if self.should_stop and self.should_stop():
                        from .loop import Stopped  # noqa: PLC0415 - loop imports this module's types
                        raise Stopped()  # leaving the `with` closes the connection
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if "error" in chunk:  # some servers report a failure mid-stream
                        raise TurnError(str(chunk["error"])[:300])
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                        if text:
                            content.append(text)
                            if on_delta:
                                on_delta(text)
                        for tc in delta.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", len(calls)), {"id": "", "name": "", "args": ""})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            args = fn.get("arguments")
                            if isinstance(args, dict):
                                args = json.dumps(args)
                            if args:
                                slot["args"] += args
                        finish = choice.get("finish_reason") or finish
        except (TimeoutError, ConnectionError, OSError) as e:
            raise TurnError(f"the stream from {self.base_url} dropped: {e}") from e

        tool_calls = [ToolCall(s["id"], s["name"], s["args"]) for _, s in sorted(calls.items())]
        return TurnResult(200, "".join(content), tool_calls, finish)


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        raw = e.read().decode("utf-8", "replace")
        data = json.loads(raw)
        err = data.get("error", data)
        return (err.get("message") if isinstance(err, dict) else str(err))[:300]
    except Exception:  # noqa: BLE001
        return (e.reason or "error") if isinstance(e.reason, str) else "error"
