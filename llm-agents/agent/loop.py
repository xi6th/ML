"""One agent turn loop, shared by every agent (a port of Daymark's `internal/ai/loop.go`).

Stream the model's answer, run the tool calls it makes, repeat, and report progress through callbacks.
Behaviour worth knowing:

* The last step (or once the call budget is spent) offers no tools, so the agent must write its answer
  from what it has gathered. A short note says so.
* An identical read-only call made twice in one run returns the first result with a nudge not to repeat it.
* At 60% of the call budget the tool result carries a reminder to stop gathering.
* A transport failure is retried twice (the text streamed so far is discarded first), then raised.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .host import Host, Outcome
from .types import Msg, ToolCall, TurnError, TurnFunc, error_code

WRAP_UP_NOTE = (
    "[The tool budget for this request is used up. Write your complete final answer now from everything you "
    "have gathered. Do not ask to continue and do not call tools. If something could not be checked, say so.]"
)
DEFAULT_OUTPUT_LIMIT = 12000

_VERBS = {
    "list": ("Looking through", "Looked through"),
    "get": ("Reading", "Read"),
    "read": ("Reading", "Read"),
    "search": ("Searching", "Searched"),
    "summarize": ("Summarising", "Summarised"),
    "dataset": ("Checking", "Checked"),
    "jsonl": ("Inspecting", "Inspected"),
    "wiki": ("Looking up", "Looked up"),
    "remember": ("Remembering", "Remembered"),
    "delete": ("Deleting", "Deleted"),
}


def describe_call(name: str, args: Any, done: bool) -> str:
    """A short human line for a tool call ("Looking through checkpoints"), for progress displays."""
    tool = name.split("__", 1)[-1]
    verb, *rest = tool.split("_")
    target = " ".join(rest)
    if verb in _VERBS:
        word = _VERBS[verb][1 if done else 0]
        label = f"{word} {target}".strip()
    else:
        label = f"{'Ran' if done else 'Running'} {tool.replace('_', ' ')}"
    if isinstance(args, dict):
        for key in ("path", "name", "log", "title", "pattern"):
            if isinstance(args.get(key), str) and args[key]:
                return f"{label}: {args[key][:60]}"
    return label


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.I)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def lenient_parse(raw: str) -> dict:
    """Parse a tool call's arguments the way small models need: tolerate code fences, text around the
    object, and trailing commas. An empty string means no arguments. Raises ValueError when hopeless."""
    text = (raw or "").strip()
    if not text:
        return {}
    candidates = [text]
    unfenced = _FENCE.sub("", text).strip()
    candidates.append(unfenced)
    start, end = unfenced.find("{"), unfenced.rfind("}")
    if start != -1 and end > start:
        candidates.append(unfenced[start : end + 1])
    for c in candidates:
        for attempt in (c, _TRAILING_COMMA.sub(r"\1", c)):
            try:
                value = json.loads(attempt)
            except (ValueError, TypeError):
                continue
            if value is None:
                return {}
            if isinstance(value, dict):
                return value
    raise ValueError("The arguments were not a valid JSON object.")


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n[Output cut at {limit} characters.]"


@dataclass
class Step:
    label: str
    ok: bool = True
    write: bool = False
    error: str = ""

    def to_dict(self) -> dict:
        d = {"label": self.label, "ok": self.ok, "write": self.write}
        if self.error:
            d["error"] = self.error
        return d


@dataclass
class LoopOptions:
    system: str
    history: list[Msg]
    host: Host = field(default_factory=Host)
    max_steps: int = 12  # model turns; the last one has no tools
    max_calls: int = 40  # tool calls
    on_delta: Callable[[str], None] | None = None
    on_working: Callable[[str], None] | None = None
    on_step: Callable[[Step], None] | None = None
    on_discard: Callable[[], None] | None = None  # text streamed before a tool call is not the answer
    should_stop: Callable[[], bool] | None = None  # e.g. the HTTP client went away
    retry_delay: float = 1.5


@dataclass
class LoopResult:
    reply: str = ""
    steps: list[Step] = field(default_factory=list)
    error: str = ""  # an error_code when the model refused or was unreachable
    detail: str = ""


class Stopped(Exception):
    """The caller asked the loop to stop."""


def run_loop(turn: TurnFunc, o: LoopOptions) -> LoopResult:
    host = o.host
    messages: list[Msg] = [{"role": "system", "content": o.system}, *o.history]
    steps: list[Step] = []
    calls = 0
    reply = ""
    seen: dict[str, Outcome] = {}  # identical reads in this run, so the same lookup is never paid for twice
    streamed = False

    def on_delta(text: str) -> None:
        nonlocal streamed
        streamed = True
        if o.on_delta:
            o.on_delta(text)

    def discard() -> None:
        nonlocal streamed
        streamed = False
        if o.on_discard:
            o.on_discard()

    for t in range(o.max_steps):
        if o.should_stop and o.should_stop():
            raise Stopped()
        wrap_up = t == o.max_steps - 1 or calls >= o.max_calls
        if wrap_up and t > 0:
            messages.append({"role": "user", "content": WRAP_UP_NOTE})
        offered = [] if wrap_up else host.defs

        result = None
        for attempt in range(3):  # a dropped connection mid-run should cost a retry, not the whole answer
            streamed = False
            try:
                result = turn(messages, offered, on_delta)
                break
            except TurnError:
                if attempt >= 2:
                    raise
                discard()
                time.sleep(o.retry_delay * (attempt + 1))
        assert result is not None
        if result.status != 200:
            return LoopResult(error=error_code(result.status), detail=result.detail, steps=steps)

        tool_calls = [] if wrap_up else [c for c in result.tool_calls if c.name]
        if not tool_calls:
            reply = (result.content or "").strip()
            break
        if result.content:  # text written before a tool call is not the answer
            discard()

        for i, c in enumerate(tool_calls):
            if not c.id:
                c.id = f"call_{t}_{i}"
        messages.append(
            {
                "role": "assistant",
                "content": result.content or "",
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
                    for c in tool_calls
                ],
            }
        )
        for call in tool_calls:
            if o.should_stop and o.should_stop():
                raise Stopped()
            outcome, step = _run_call(call, host, o, calls, seen)
            calls += 1
            if int(o.max_calls * 0.6) <= calls < o.max_calls:
                outcome.text += (
                    f"\n\n[You have made {calls} calls already. You almost certainly have what you need: stop "
                    "gathering and write the answer now, unless one specific fact is still missing.]"
                )
            steps.append(step)
            if o.on_step:
                o.on_step(step)
            limit = outcome.max or DEFAULT_OUTPUT_LIMIT
            messages.append({"role": "tool", "tool_call_id": call.id, "content": truncate(outcome.text, limit)})

    if reply and not streamed and o.on_delta:
        o.on_delta(reply)  # a model that did not stream still shows its answer
    return LoopResult(reply=reply, steps=steps)


def _run_call(call: ToolCall, host: Host, o: LoopOptions, calls: int, seen: dict[str, Outcome]) -> tuple[Outcome, Step]:
    name = call.name
    try:
        args: Any = lenient_parse(call.arguments)
        parse_error = ""
    except ValueError as e:
        args, parse_error = {}, str(e)

    def describe(done: bool) -> str:
        if host.describe:
            return host.describe(name, args, done)
        return describe_call(name, args, done)

    if o.on_working:
        o.on_working(describe(False))

    key = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
    if parse_error:
        outcome = Outcome(False, f"{parse_error} Send the arguments as one JSON object.")
    elif calls >= o.max_calls:
        outcome = Outcome(False, "Too many tool calls in one request. Stop and report what is done.")
    elif key in seen:
        prev = seen[key]
        outcome = Outcome(
            prev.ok,
            "(You already made this exact call; here is the same result again. Do not repeat it: use what you "
            "have, or ask for something different.)\n" + prev.text,
            prev.write,
            prev.max,
            prev.feature,
            prev.tool,
        )
    else:
        outcome = host.call_tool(name, args)
        if outcome.ok and not outcome.write:
            seen[key] = outcome
    step = Step(label=describe(True), ok=outcome.ok, write=outcome.write)
    if not outcome.ok:
        step.error = outcome.text[:160]
    return outcome, step
