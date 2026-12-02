"""Tool calling for the small Qwen model: everything the server, the evaluation, the data builder and the
trainer must agree on, so that what the model is trained on is exactly what it sees when serving.

* compact_tools / compact_system: Daymark sends ~10,000 characters of system prompt and full JSON schemas
  per request; on a CPU that is minutes of prompt processing. The compact forms keep what a model needs to
  choose a tool and fill its arguments (names, types, enums, required) and drop the rest.
* parse_tool_calls / ToolCallFilter: Qwen writes a call as <tool_call>{"name": ..., "arguments": {...}}</tool_call>;
  these turn that text into OpenAI-style tool calls, also while the text is streaming.
* validate_args: a JSON Schema subset check against Daymark's REAL (uncompacted) schemas, so "valid
  arguments" means "Daymark would accept them".
* agent_tool_defs / build_system: the tool set and system prompt of each Daymark agent, from the files
  exported into data/daymark/ (tools.json from the MCP servers, agents.json from the Go services).
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

DATA_DIR = Path(os.environ.get("DAYMARK_DATA_DIR") or Path(__file__).resolve().parent / "data" / "daymark")
OPEN_TAG, CLOSE_TAG = "<tool_call>", "</tool_call>"
MAX_ROLE_CHARS = 600

SYSTEM_HEADER = (
    "You are an agent inside the Daymark planning app. Your tools read and change the user's real data "
    "immediately, so look things up before changing them, never invent ids, and do exactly what was asked. "
    "Call a tool when the request needs the user's data, with exactly the arguments it needs. When the "
    "request needs no data (a greeting, a general question), just answer. Never say you lack access to the user's "
    "tasks, notes, courses, lectures, calendar or other data: that is what your tools are for, and if you are unsure which "
    "one fits, call the closest. After tool results come back, reply briefly in plain language saying what you found or did."
)


# --------------------------------------------------------------------------- the exported Daymark definitions


@lru_cache(maxsize=1)
def load_tools() -> dict[str, list[dict]]:
    """feature -> the tools Daymark's MCP servers export (destructive ones are never offered to agents)."""
    return json.loads((DATA_DIR / "tools.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def load_agents() -> dict[str, dict]:
    return {a["ID"]: a for a in json.loads((DATA_DIR / "agents.json").read_text("utf-8"))}


def _openai(feature: str, t: dict) -> dict:
    return {"type": "function", "function": {"name": f"{feature}__{t['name']}", "description": t["description"], "parameters": t["inputSchema"]}}


def agent_tool_defs(agent_id: str) -> list[dict]:
    """The FULL tool definitions an agent is offered, in the order Daymark offers them: its write features (all
    tools), its read features (tools that change nothing), then the shared memory. Names are feature__tool."""
    agent, tools = load_agents()[agent_id], load_tools()
    out: list[dict] = []
    seen: set[str] = set()

    def add(feature: str, reads_only: bool) -> None:
        for t in tools.get(feature, []):
            name = f"{feature}__{t['name']}"
            if name in seen or (t["write"] and reads_only):
                continue
            seen.add(name)
            out.append(_openai(feature, t))

    for f in agent["Write"]:
        add(f, False)
    for f in agent["Read"]:
        add(f, True)
    add("memory", False)
    return out


def build_system(agent_id: str, today: str) -> str:
    """The compact system prompt of an agent (what compact_system turns Daymark's real prompt into)."""
    role = load_agents()[agent_id]["Role"]
    return _compose(role, today)


def _compose(role: str, today: str) -> str:
    return f"{SYSTEM_HEADER}\n\nYour role: {role[:MAX_ROLE_CHARS].rstrip()}\n\nToday is {today}."


def compact_system(text: str) -> str:
    """Daymark's long agent prompt -> the compact one. A prompt that is not an agent prompt (no 'Your role:'
    paragraph) is returned unchanged."""
    role = today = None
    for para in text.split("\n\n"):
        if para.startswith("Your role: ") and role is None:
            role = para[len("Your role: "):]
        elif para.startswith("Today is "):
            today = para[len("Today is "):].rstrip(".")
    if role is None:
        return text
    return _compose(role, today or "unknown")


# --------------------------------------------------------------------------- compaction of tool schemas

_DATE_PATTERN = re.compile(r"\\d\{4\}-\\d\{2\}-\\d\{2\}")


def _first_sentence(text: str, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    cut = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    return cut if len(cut) <= limit else cut[: limit - 1].rstrip() + "…"


def _compact_schema(s: dict, depth: int = 0) -> dict:
    if "anyOf" in s:  # a reference: an id (number) or a title (string); a model writes one string/number
        out: dict[str, Any] = {"type": "string"}
        if s.get("description"):
            out["description"] = s["description"][:60]
        return out
    kind = s.get("type", "string")
    if "enum" in s:
        return {"type": kind, "enum": s["enum"]}
    if kind == "string":
        if _DATE_PATTERN.search(s.get("pattern", "")):
            return {"type": "string", "description": "YYYY-MM-DD"}
        return {"type": "string"}
    if kind == "array":
        items = s.get("items", {"type": "string"})
        return {"type": "array", "items": _compact_schema(items, depth + 1)}
    if kind == "object":
        if depth >= 3:
            return {"type": "object"}
        out = {"type": "object", "properties": {k: _compact_schema(v, depth + 1) for k, v in s.get("properties", {}).items()}}
        if s.get("required"):
            out["required"] = s["required"]
        return out
    return {"type": kind}


def compact_tool(tool: dict) -> dict:
    fn = tool["function"]
    return {"type": "function", "function": {
        "name": fn["name"],
        "description": _first_sentence(fn.get("description", "")),
        "parameters": _compact_schema(fn.get("parameters") or {"type": "object", "properties": {}}),
    }}


def compact_tools(tools: list[dict]) -> list[dict]:
    return [compact_tool(t) for t in tools]


# --------------------------------------------------------------------------- parsing the model's calls

_CALL_RE = re.compile(re.escape(OPEN_TAG) + r"\s*(.*?)\s*" + re.escape(CLOSE_TAG), re.S)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def _load_call(blob: str) -> dict | None:
    for attempt in (blob, _TRAILING_COMMA.sub(r"\1", blob)):
        try:
            obj = json.loads(attempt)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"]:
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):  # a model that double-encodes its arguments
                try:
                    args = json.loads(args)
                except ValueError:
                    return None
            if args is None:
                args = {}
            if isinstance(args, dict):
                return {"name": obj["name"], "arguments": args}
    return None


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """(the text before the first call, the calls) from a generated answer. A call whose JSON cannot be read
    is not a call: it stays in the text, so the user sees something instead of nothing."""
    calls, spans = [], []
    for m in _CALL_RE.finditer(text):
        call = _load_call(m.group(1))
        if call:
            calls.append(call)
            spans.append(m.span())
    if not calls:
        return text.strip(), []
    return text[: spans[0][0]].strip(), calls


def to_openai_calls(calls: list[dict], start: int = 0) -> list[dict]:
    """OpenAI tool_calls: arguments are a JSON string."""
    import uuid

    return [
        {"index": start + i, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
         "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
        for i, c in enumerate(calls)
    ]


class ToolCallFilter:
    """Sits on a stream of text pieces: passes ordinary text through and holds back everything from the first
    <tool_call> on (and any tail that might be the start of the marker), so a call is never shown as text."""

    def __init__(self) -> None:
        self.buf, self.in_call = "", False

    def feed(self, piece: str) -> str:
        self.buf += piece
        if self.in_call:
            return ""
        i = self.buf.find(OPEN_TAG)
        if i != -1:
            out, self.buf, self.in_call = self.buf[:i], self.buf[i:], True
            return out
        hold = 0
        for k in range(min(len(OPEN_TAG) - 1, len(self.buf)), 0, -1):
            if self.buf.endswith(OPEN_TAG[:k]):
                hold = k
                break
        out, self.buf = self.buf[: len(self.buf) - hold], self.buf[len(self.buf) - hold:]
        return out

    def finish(self) -> tuple[str, list[dict]]:
        """(text still owed to the client, the tool calls). Held text that holds no readable call is returned as text."""
        rest, self.buf = self.buf, ""
        if not self.in_call:
            return rest, []
        before, calls = parse_tool_calls(rest)
        return ("" if calls else rest.strip()), calls


# --------------------------------------------------------------------------- validating arguments


def validate_args(schema: dict, value: Any, path: str = "arguments") -> list[str]:
    """Errors of `value` against a JSON Schema subset (what Daymark's tools use). Empty means valid."""
    errs: list[str] = []
    if "anyOf" in schema:
        if not any(not validate_args(s, value, path) for s in schema["anyOf"]):
            errs.append(f"{path}: matches none of the allowed types")
        return errs
    kind = schema.get("type")
    if kind == "string":
        if not isinstance(value, str):
            return [f"{path}: must be a string"]
        if "enum" in schema and value not in schema["enum"]:
            errs.append(f"{path}: {value!r} is not one of {schema['enum']}")
        if len(value) < schema.get("minLength", 0):
            errs.append(f"{path}: too short")
        if len(value) > schema.get("maxLength", 10**9):
            errs.append(f"{path}: too long")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append(f"{path}: {value!r} does not match {schema['pattern']}")
    elif kind in ("integer", "number"):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not ok or (kind == "integer" and value != int(value)):
            return [f"{path}: must be {'a whole number' if kind == 'integer' else 'a number'}"]
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: above {schema['maximum']}")
    elif kind == "boolean":
        if not isinstance(value, bool):
            errs.append(f"{path}: must be true or false")
    elif kind == "array":
        if not isinstance(value, list):
            return [f"{path}: must be a list"]
        if len(value) < schema.get("minItems", 0):
            errs.append(f"{path}: too few items")
        if len(value) > schema.get("maxItems", 10**9):
            errs.append(f"{path}: too many items")
        for i, v in enumerate(value):
            errs += validate_args(schema.get("items", {}), v, f"{path}[{i}]")
    elif kind == "object" or "properties" in schema:
        if not isinstance(value, dict):
            return [f"{path}: must be an object"]
        for r in schema.get("required", []):
            if value.get(r) is None:
                errs.append(f"{path}: missing required '{r}'")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                errs += validate_args(props[k], v, f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unknown argument '{k}'")
    return errs


# --------------------------------------------------------------------------- repairing small-model slips

_ISO_DATETIME = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ]\d{2}:\d{2}")
_DROP = object()  # "this optional value says nothing": leave the argument out


def _repair(schema: dict, v: Any) -> Any:
    if v is None:
        return _DROP
    if "anyOf" in schema:  # a reference (id or title) or similar: keep what already fits one alternative
        if v == "":
            return _DROP
        for alt in schema["anyOf"]:
            r = _repair(alt, v)
            if r is not _DROP and not validate_args(alt, r):
                return r
        return v
    kind = schema.get("type")
    if kind == "string":
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
        if not isinstance(v, str):
            return v
        v = v.strip()
        if "enum" in schema and v not in schema["enum"]:
            v = next((e for e in schema["enum"] if e.lower() == v.lower()), v)
        if "pattern" in schema and not re.search(schema["pattern"], v):
            m = _ISO_DATETIME.match(v)
            if m and re.search(schema["pattern"], m.group(1)):
                v = m.group(1)  # "2026-12-05T00:00:00Z" -> "2026-12-05"
        return _DROP if v == "" else v  # an empty optional string says nothing (a required one is kept by the caller)
    if kind in ("integer", "number"):
        if isinstance(v, str):
            try:
                v = float(v.strip())
            except ValueError:
                return v
        if kind == "integer" and isinstance(v, float) and v == int(v):
            v = int(v)
        return v
    if kind == "boolean":
        return {"true": True, "false": False}.get(v.lower(), v) if isinstance(v, str) else v
    if kind == "array":
        if isinstance(v, str) and (schema.get("items") or {}).get("type") == "string":
            v = [v] if v.strip() else []
        if not isinstance(v, list):
            return v
        items = [_repair(schema.get("items", {}), x) for x in v]
        items = [x for x in items if x is not _DROP]
        return _DROP if not items else items
    if kind == "object" or "properties" in schema:
        if not isinstance(v, dict):
            return v
        props, required, out = schema.get("properties", {}), set(schema.get("required", [])), {}
        for k, val in v.items():
            if props and k not in props:
                continue  # an argument the tool does not have
            r = _repair(props.get(k, {}), val)
            if r is _DROP:
                if k in required:
                    out[k] = val  # a required value is never dropped: it stays and is reported as invalid
                continue
            out[k] = r
        return out
    return v


def repair_arguments(schema: dict, arguments: Any) -> Any:
    """The arguments with the obvious slips of a small model fixed against the tool's real schema: empty optional
    values and unknown arguments are left out, a date-time becomes a date, an enum's case is corrected, numbers
    written as text become numbers. Nothing is invented, and arguments that were already valid come back unchanged."""
    repaired = _repair(schema, arguments)
    return arguments if repaired is _DROP else repaired


def _squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_tool_name(name: str, offered: list[str] | set[str]) -> str | None:
    """The offered tool a model's name for a tool most plausibly means, or None. Small models drop a prefix
    ("web" for "ask_web", "create_task" for "tasks__create_task") or change the separators ("tasks_create_task").
    Only a name that is exactly one offered tool after ignoring case and separators, or that is the unique ending of
    one, is accepted: a guess between several tools is never made."""
    if name in offered:
        return name
    key = _squash(name)
    if not key:
        return None
    same = [o for o in offered if _squash(o) == key]
    if len(same) == 1:
        return same[0]
    ends = [o for o in offered if _squash(o).endswith(key)]
    return ends[0] if len(ends) == 1 and len(key) >= 3 else None


def repair_call(call: dict, schemas: dict[str, dict]) -> dict:
    """A parsed call {name, arguments} with its tool name resolved against the offered tools (`schemas` is name -> the
    tool's full parameter schema) and its arguments repaired against that tool's schema."""
    name = resolve_tool_name(call["name"], set(schemas))
    if name is None:
        return call
    return {**call, "name": name, "arguments": repair_arguments(schemas[name], call["arguments"])}


def fill_request(call: dict, schemas: dict[str, dict], user_text: str) -> dict:
    """Sol's ask_* tools take one `request` for a specialist who cannot see the conversation. A small model often leaves
    it out or shrinks it to a word ("today"); the user's own message is then the complete request. A request the model
    wrote that is at least as long as the user's message is kept."""
    props = (schemas.get(call["name"]) or {}).get("properties", {})
    text = (user_text or "").strip()
    if "request" not in props or not text:
        return call
    current = call["arguments"].get("request") if isinstance(call["arguments"], dict) else None
    if isinstance(current, str) and len(current.strip()) >= len(text):
        return call
    return {**call, "arguments": {**(call["arguments"] if isinstance(call["arguments"], dict) else {}), "request": text}}


# --------------------------------------------------------------------------- a safety net for the guide (Sol)

# What each specialist is about, in the words people use: (strong words, weak words). A weak word (a time word such as
# "today") hints at a topic but never decides it. Words are matched by stem ("lectures" = "lecture"); entries with a space or
# a hyphen match as phrases.
ROUTES: dict[str, tuple[set[str], set[str]]] = {
    "tasks": ({"task", "todo", "to-do", "overdue", "deadline", "subtask", "bug", "story", "stories", "due"}, set()),
    "projects": ({"project", "roadmap", "milestone"}, {"plan"}),
    "goals": ({"goal", "epic", "objective"}, {"progress"}),
    "meals": ({"meal", "breakfast", "lunch", "dinner", "recipe", "groceries", "cook", "eat"}, {"food"}),
    "notes": ({"note", "journal", "jot"}, set()),
    "ideas": ({"idea", "brainstorm", "brain dump"}, set()),
    "wins": ({"win", "achievement", "accomplishment", "accomplished", "achieved"}, set()),
    "wellness": ({"sleep", "slept", "energy", "water", "exercise", "workout", "mood", "wellbeing", "wellness", "check-in", "checkin"}, set()),
    "calendar": ({"calendar", "agenda", "schedule", "appointment"}, {"today", "tomorrow", "week", "upcoming"}),
    "insights": ({"weekly review", "monthly review", "overview", "summary", "workload", "how am i doing"}, {"review"}),
    "courses": ({"course", "lesson", "lecture", "class", "module", "syllabus", "certificate", "study", "curriculum"}, {"learn", "learning"}),
    "quizzes": ({"quiz", "practice test"}, {"test"}),
    "flashcards": ({"flashcard", "flash card", "spaced repetition", "memorise", "memorize"}, {"revise", "card"}),
    "oreilly": ({"o'reilly", "oreilly"}, {"book", "chapter"}),
    "web": ({"news", "latest", "internet", "online", "google", "website", "fact-check", "headline"}, {"current", "search"}),
    "visa": ({"visa", "immigration", "brp", "sponsor", "graduate route", "entry clearance", "biometric"}, {"passport"}),
}
_WORD = re.compile(r"[a-z0-9][a-z0-9'-]*")


def _forms(word: str) -> set[str]:
    """The word and its singular forms, so "classes" matches "class" and "lectures" matches "lecture"."""
    out = {word}
    if len(word) > 3 and word.endswith("s"):
        out.add(word[:-1])
    if len(word) > 4 and word.endswith("es"):
        out.add(word[:-2])
    return out


def route_fallback(user_text: str, offered: list[str] | set[str]) -> dict | None:
    """When the guide answered with no tool call, the ask_* call for the one specialist the request is clearly about, or
    None. Only specialists that were offered count; the request must score on exactly one topic clearly ahead of the
    others (strong word 1.0, weak word 0.4). Anything ambiguous, and any greeting, is left as the model's own answer."""
    text = (user_text or "").lower()
    forms = set().union(*(_forms(w) for w in _WORD.findall(text))) if text else set()
    scores: dict[str, float] = {}
    for sid, (strong, weak) in ROUTES.items():
        if f"ask_{sid}" not in offered:
            continue
        score = 0.0
        for words, weight in ((strong, 1.0), (weak, 0.4)):
            for w in words:
                hit = (w in text) if (" " in w or "-" in w or "'" in w) else (w in forms)
                score += weight if hit else 0.0
        if score:
            scores[sid] = score
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    if not ranked or ranked[0][1] < 0.4 or (len(ranked) > 1 and ranked[0][1] - ranked[1][1] < 0.5):
        return None
    return {"name": f"ask_{ranked[0][0]}", "arguments": {"request": user_text.strip()}}


def full_schema_of(agent_id: str, tool_name: str) -> dict | None:
    for t in agent_tool_defs(agent_id):
        if t["function"]["name"] == tool_name:
            return t["function"]["parameters"]
    return None
