"""Shared types of the agent layer (Daymark's `internal/ai/types.go`)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

# A chat message in chat-completions shape: {role, content, tool_calls?, tool_call_id?}.
Msg = dict


@dataclass
class ToolCall:
    """A tool call the model made. `arguments` is the raw JSON text, exactly as the model wrote it."""

    id: str
    name: str
    arguments: str


@dataclass
class TurnResult:
    """One model turn of the agent loop. status 200 is success; anything else is an error for error_code()."""

    status: int = 200
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    detail: str = ""  # the server's own words when status is not 200


class TurnError(Exception):
    """A transport failure (connection dropped, server error). The loop retries these."""


# Runs one model turn, streaming text through on_delta (may be None): (messages, tools, on_delta) -> TurnResult.
TurnFunc = Callable[[list, list, "Callable[[str], None] | None"], TurnResult]


def error_code(status: int) -> str:
    """A short code the caller can branch on, from an HTTP status."""
    return {
        400: "bad_request",
        401: "auth",
        403: "auth",
        404: "model_missing",
        429: "rate_limited",
    }.get(status, "unavailable")
