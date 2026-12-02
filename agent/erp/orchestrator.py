"""The orchestrator: decide which module specialists a task belongs to, run them in parallel, merge the answers.

Two layers, because a 1.5B model is unreliable at choosing between nine specialists:

1. `plan(task)`: deterministic keyword routing. Fast, free, explainable (it says which words matched), and
   testable. A task can go to several modules; a task it cannot place returns `fallback=True`.
2. `dispatch(task, runner)`: runs the assignments concurrently. A specialist that fails or needs a
   clarification (e.g. "which company?") is reported without sinking the others.

The `runner` is pluggable: `ToolOnlyRunner` (no model, runs each module's overview reports) for tests and
dashboards; in the agent runtime the specialists run through their own tool-calling loop (see runtime.py).
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Protocol

from .modules import MODULES, ModuleSpec, module_by_id

from ..tool import Server

MAX_MODULES = 3  # a task touching more than this is better answered in two steps
RELATIVE_CUTOFF = 0.5  # a module is picked when its score is at least this share of the best score


@dataclass(frozen=True)
class Assignment:
    module: str
    request: str  # a complete, self-contained request: specialists cannot see the conversation
    matched: tuple[str, ...]  # the words that put the task here
    score: int
    company: str | None = None


@dataclass
class Plan:
    task: str
    assignments: list[Assignment] = field(default_factory=list)
    fallback: bool = False  # nothing matched: hand the task to the model-based guide (or ask the user)


@dataclass
class Outcome:
    module: str
    ok: bool
    text: str
    seconds: float
    needs: str | None = None  # set when the specialist needs the user to clarify something


@dataclass
class Report:
    plan: Plan
    outcomes: list[Outcome]

    @property
    def text(self) -> str:
        if self.plan.fallback:
            return "No module recognised in this request. Ask which area it concerns, or pass it to the model-based guide."
        parts = []
        for o in self.outcomes:
            label = module_by_id(o.module).label
            parts.append("## " + label + ("\n" + o.text if o.ok else "\n(" + (o.needs or o.text) + ")"))
        return "\n\n".join(parts)


class Runner(Protocol):
    def __call__(self, a: Assignment) -> str: ...


# --------------------------------------------------------------------------- routing


def _pattern(phrase: str) -> re.Pattern:
    # whole words, with an optional plural on the last word: "invoice" matches "invoices", "p&l" matches "P&L"
    return re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?:s|es)?(?![a-z0-9])", re.I)


_PATTERNS = {m.id: [(kw, w, _pattern(kw)) for kw, w in m.keywords.items() if w > 0] for m in MODULES}


def score(task: str, module_id: str) -> tuple[int, tuple[str, ...]]:
    total, hits = 0, []
    for kw, weight, pat in _PATTERNS[module_id]:
        if pat.search(task):
            total += weight
            hits.append(kw)
    return total, tuple(hits)


def detect_company(task: str, names: list[str]) -> str | None:
    """The longest known company name that appears in the task (case-insensitive), else None."""
    found = [n for n in names if n and re.search(r"(?<![a-z0-9])" + re.escape(n) + r"(?![a-z0-9])", task, re.I)]
    return max(found, key=len) if found else None


def plan(task: str, companies: list[str] | None = None, modules: tuple[ModuleSpec, ...] = MODULES) -> Plan:
    task = task.strip()
    scored = [(m, *score(task, m.id)) for m in modules]
    scored = [s for s in scored if s[1] > 0]
    if not scored:
        return Plan(task, [], fallback=True)
    scored.sort(key=lambda s: -s[1])
    best = scored[0][1]
    picked = [s for s in scored if s[1] >= max(1, RELATIVE_CUTOFF * best)][:MAX_MODULES]
    company = detect_company(task, companies or [])
    several = len(picked) > 1
    out = []
    for m, sc, hits in picked:
        request = task + ("\n\n(Answer only the part of this request that concerns " + m.label + ": " + m.feature + ".)" if several else "")
        out.append(Assignment(m.id, request, hits, sc, company))
    return Plan(task, out)


# --------------------------------------------------------------------------- running


class ToolOnlyRunner:
    """No model: run each module's overview tools and return their JSON. For tests and dashboards."""

    def __init__(self, servers: dict[str, Server]):
        self.servers = servers

    def __call__(self, a: Assignment) -> str:
        spec, server = module_by_id(a.module), self.servers[a.module]
        results = {}
        for tool, fixed in spec.overview:
            args = dict(fixed)
            if a.company:
                args["company"] = a.company
            res = server.find(tool).call(args)
            if res.is_error:
                raise NeedsInput(res.text)
            results[tool] = json.loads(res.text)
        return json.dumps(results, indent=1, default=str)


class NeedsInput(Exception):
    """A specialist could not answer without the user clarifying something."""


def dispatch(task: str, runner: Runner, companies: list[str] | None = None, max_workers: int = 4) -> Report:
    p = plan(task, companies)
    if p.fallback:
        return Report(p, [])

    def one(a: Assignment) -> Outcome:
        t0 = time.monotonic()
        try:
            return Outcome(a.module, True, runner(a), time.monotonic() - t0)
        except NeedsInput as e:
            return Outcome(a.module, False, str(e), time.monotonic() - t0, needs=str(e))
        except Exception as e:  # noqa: BLE001 - one failing specialist must not sink the others
            return Outcome(a.module, False, type(e).__name__ + ": " + str(e), time.monotonic() - t0)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        outcomes = list(pool.map(one, p.assignments))  # keeps the plan's order
    return Report(p, outcomes)
