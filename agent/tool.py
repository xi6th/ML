"""The framework every agent tool is built on (a port of Daymark's Go `internal/tool`).

A tool is defined once: a name, a description, typed inputs, and flags. That one definition

* validates the arguments a model sends (so a bad call comes back as a message the model can fix),
* produces the JSON Schema offered to the model (OpenAI function calling) and to MCP clients, and
* is served two ways: in-process to the agents (host.py) and as a stdio MCP server (mcp.py).

Flags: `write` (changes data), `destructive` (deletes: never offered to the agents, and left out of
the MCP server unless asked), `open` (reaches outside the project, e.g. the internet).
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from typing import Any, Callable

DEFAULT_TIMEOUT = 60.0
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="agent-tool")


class ToolError(Exception):
    """A failure the model should see and may recover from (bad argument, missing file...)."""


# --------------------------------------------------------------------------- schema


@dataclass(frozen=True)
class Schema:
    """One value a tool accepts. Build with string(), integer(), number(), boolean(), choice(), array()."""

    kind: str  # string | integer | number | boolean | array
    desc: str = ""
    enum: tuple = ()
    min: float | None = None  # min length (string/array) or min value (numbers)
    max: float | None = None
    items: "Schema | None" = None
    optional: bool = False

    def describe(self, text: str) -> "Schema":
        return replace(self, desc=text)

    def opt(self) -> "Schema":
        return replace(self, optional=True)

    def at_least(self, n: float) -> "Schema":
        return replace(self, min=n)

    def at_most(self, n: float) -> "Schema":
        return replace(self, max=n)

    def to_json(self) -> dict:
        out: dict[str, Any] = {"type": self.kind}
        if self.desc:
            out["description"] = self.desc
        if self.enum:
            out["enum"] = list(self.enum)
        if self.kind == "string":
            if self.min is not None:
                out["minLength"] = int(self.min)
            if self.max is not None:
                out["maxLength"] = int(self.max)
        elif self.kind in ("integer", "number"):
            if self.min is not None:
                out["minimum"] = self.min
            if self.max is not None:
                out["maximum"] = self.max
        elif self.kind == "array":
            out["items"] = (self.items or string()).to_json()
            if self.min is not None:
                out["minItems"] = int(self.min)
            if self.max is not None:
                out["maxItems"] = int(self.max)
        return out

    def check(self, value: Any, path: str) -> Any:
        """The value, coerced where a model is likely to be sloppy ("5" for 5), or a ToolError."""
        k = self.kind
        if k == "string":
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                value = str(value)
            if not isinstance(value, str):
                raise ToolError(f"'{path}' must be a string")
            if self.enum and value not in self.enum:
                raise ToolError(f"'{path}' must be one of: {', '.join(self.enum)}")
            if self.min is not None and len(value) < self.min:
                raise ToolError(f"'{path}' must be at least {int(self.min)} characters")
            if self.max is not None and len(value) > self.max:
                raise ToolError(f"'{path}' must be at most {int(self.max)} characters")
            return value
        if k in ("integer", "number"):
            if isinstance(value, bool):
                raise ToolError(f"'{path}' must be a number")
            if isinstance(value, str):
                try:
                    value = float(value.strip())
                except ValueError:
                    raise ToolError(f"'{path}' must be a number") from None
            if not isinstance(value, (int, float)):
                raise ToolError(f"'{path}' must be a number")
            if k == "integer":
                if value != int(value):
                    raise ToolError(f"'{path}' must be a whole number")
                value = int(value)
            if self.min is not None and value < self.min:
                raise ToolError(f"'{path}' must be at least {self.min:g}")
            if self.max is not None and value > self.max:
                raise ToolError(f"'{path}' must be at most {self.max:g}")
            return value
        if k == "boolean":
            if isinstance(value, str) and value.lower() in ("true", "false"):
                return value.lower() == "true"
            if not isinstance(value, bool):
                raise ToolError(f"'{path}' must be true or false")
            return value
        if k == "array":
            if not isinstance(value, list):
                raise ToolError(f"'{path}' must be a list")
            if self.min is not None and len(value) < self.min:
                raise ToolError(f"'{path}' needs at least {int(self.min)} items")
            if self.max is not None and len(value) > self.max:
                raise ToolError(f"'{path}' allows at most {int(self.max)} items")
            inner = self.items or string()
            return [inner.check(v, f"{path}[{i}]") for i, v in enumerate(value)]
        raise ToolError(f"'{path}' has an unsupported type")


def string() -> Schema:
    return Schema("string")


def integer() -> Schema:
    return Schema("integer")


def number() -> Schema:
    return Schema("number")


def boolean() -> Schema:
    return Schema("boolean")


def choice(*values: str) -> Schema:
    return Schema("string", enum=tuple(values))


def array(items: Schema | None = None) -> Schema:
    return Schema("array", items=items or string())


@dataclass(frozen=True)
class Prop:
    name: str
    schema: Schema


def P(name: str, schema: Schema) -> Prop:
    return Prop(name, schema)


# --------------------------------------------------------------------------- args and results


class Args(dict):
    """A tool's validated arguments. Optional ones are simply absent; accessors return defaults."""

    def has(self, k: str) -> bool:
        return self.get(k) is not None

    def str(self, k: str, default: str = "") -> str:  # noqa: A003 - mirrors the Go accessor names
        return default if not self.has(k) else str(self[k])

    def int(self, k: str, default: int = 0) -> int:  # noqa: A003
        return default if not self.has(k) else int(self[k])

    def bool(self, k: str, default: bool = False) -> bool:  # noqa: A003
        return default if not self.has(k) else bool(self[k])

    def list(self, k: str) -> list:  # noqa: A003
        v = self.get(k)
        return v if isinstance(v, list) else []


@dataclass
class Result:
    text: str
    is_error: bool = False


def to_text(value: Any) -> str:
    if value is None:
        return "Done."
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=1, default=str)


# --------------------------------------------------------------------------- definitions


@dataclass(frozen=True)
class Def:
    """One tool."""

    name: str
    description: str
    run: Callable[[Args], Any]
    input: tuple[Prop, ...] = ()
    write: bool = False  # changes data
    destructive: bool = False  # deletes (never offered to the agents)
    open: bool = False  # reaches outside the project (the internet)
    timeout: float = 0  # seconds; 0 = the default (60 s)
    max_output: int = 0  # 0 = the default (12,000 characters when handed to a model)

    def schema(self) -> dict:
        """The JSON Schema of the tool's arguments (for OpenAI function calling and MCP)."""
        props = {p.name: p.schema.to_json() for p in self.input}
        required = [p.name for p in self.input if not p.schema.optional]
        out: dict[str, Any] = {"type": "object", "properties": props}
        if required:
            out["required"] = required
        return out

    def validate(self, raw: Any) -> Args:
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ToolError("The arguments must be a JSON object.")
        out = Args()
        for p in self.input:
            if raw.get(p.name) is None:
                if not p.schema.optional:
                    raise ToolError(f"Missing required argument '{p.name}'.")
                continue
            out[p.name] = p.schema.check(raw[p.name], p.name)
        return out  # unknown keys are dropped: small models add extras

    def call(self, raw: Any) -> Result:
        """Validate and run. Never raises: failures come back as an error Result the model can read."""
        try:
            args = self.validate(raw)
        except ToolError as e:
            return Result(f"Invalid arguments for {self.name}: {e}", True)
        limit = self.timeout or DEFAULT_TIMEOUT
        future = _POOL.submit(self.run, args)
        try:
            return Result(to_text(future.result(timeout=limit)))
        except FutureTimeout:
            future.cancel()
            return Result(f"{self.name} took longer than {limit:g} seconds and was stopped.", True)
        except ToolError as e:
            return Result(str(e), True)
        except Exception as e:  # noqa: BLE001 - a tool bug must not end the agent's turn
            return Result(f"{self.name} failed: {type(e).__name__}: {e}", True)


@dataclass(frozen=True)
class Server:
    """A feature's tools: what the stdio MCP servers and the in-process agent host both serve."""

    name: str  # e.g. ml-runs
    instructions: str
    tools: tuple[Def, ...] = field(default_factory=tuple)

    def find(self, name: str) -> Def | None:
        return next((t for t in self.tools if t.name == name), None)

    def without_destructive(self) -> "Server":
        """The server minus its delete tools, the same cut the in-process agents get."""
        return replace(self, tools=tuple(t for t in self.tools if not t.destructive))
