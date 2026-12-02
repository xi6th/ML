"""Running an agent turn: pick the agent, build its prompt and tools, run the loop (Daymark's `internal/ai/host.go` + api layer).

`agent="auto"` (or "concierge") is the guide, which asks the specialists. A specialist id runs that agent
directly. Specialists answer the guide through their own short loop, one level deep: they have no ask_* tools.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from .host import Host, Outcome, Toolbox
from .loop import LoopOptions, LoopResult, Step, run_loop
from .profile import active_profile
from .prompts import system_prompt
from .services import (
    CONCIERGE_ID,
    CONCIERGE_LABEL,
    Service,
    concierge_host,
    concierge_role,
    service_by_id,
    services,
    specialist_host,
)
from .tools import Context, MemoryStore, registry
from .types import Msg, TurnFunc

SPECIALIST_MAX_STEPS = 10
SPECIALIST_MAX_CALLS = 20


@dataclass
class Callbacks:
    on_agent: Callable[[str], None] | None = None  # who is answering now (a handoff)
    on_delta: Callable[[str], None] | None = None
    on_working: Callable[[str], None] | None = None
    on_step: Callable[[Step], None] | None = None
    on_discard: Callable[[], None] | None = None
    should_stop: Callable[[], bool] | None = None


@dataclass
class AgentResult:
    agent: str
    result: LoopResult
    trail: list[str] = field(default_factory=list)  # the specialists the guide asked, in order


def agent_ids() -> list[str]:
    return [CONCIERGE_ID, *(s.id for s in services())]


def preroute_enabled() -> bool:
    """ERP profile only: place the task by keyword before the guide model sees it (AGENT_PREROUTE=0 turns it off)."""
    return active_profile() == "erp" and os.environ.get("AGENT_PREROUTE", "1") != "0"


def agent_label(agent_id: str) -> str:
    svc = service_by_id(agent_id)
    return svc.label if svc else CONCIERGE_LABEL


def build_toolbox(ctx: Context | None = None) -> Toolbox:
    return Toolbox(registry(ctx))


def run_agent(
    turn: TurnFunc,
    history: list[Msg],
    agent: str = "auto",
    toolbox: Toolbox | None = None,
    ctx: Context | None = None,
    read_only: bool = False,
    max_steps: int | None = None,
    max_calls: int | None = None,
    cb: Callbacks | None = None,
    today: str | None = None,
) -> AgentResult:
    """Run one turn of the conversation `history` (user/assistant messages) and return the answer."""
    ctx = ctx or Context.default()
    toolbox = toolbox or build_toolbox(ctx)
    cb = cb or Callbacks()
    memories = MemoryStore(ctx).lines()
    trail: list[str] = []
    agent = CONCIERGE_ID if agent in ("auto", "", None) else agent

    def run_specialist(svc: Service, request: str) -> Outcome:
        trail.append(svc.id)
        if cb.on_agent:
            cb.on_agent(svc.id)
        host = specialist_host(toolbox, svc, read_only)
        inner = run_loop(
            turn,
            LoopOptions(
                system=system_prompt(svc.role, memories, read_only, today),
                history=[{"role": "user", "content": request}],
                host=host,
                max_steps=SPECIALIST_MAX_STEPS,
                max_calls=SPECIALIST_MAX_CALLS,
                on_working=cb.on_working,
                should_stop=cb.should_stop,
            ),
        )
        if cb.on_agent:
            cb.on_agent(CONCIERGE_ID)
        if inner.error:
            return Outcome(False, f"{svc.label} could not answer ({inner.error}{': ' + inner.detail if inner.detail else ''}).")
        return Outcome(True, inner.reply or f"{svc.label} had nothing to report.")

    def _quick_answer(task: str) -> AgentResult | None:
        """A plain sales / profit-and-loss question: the tool already holds the answer, so word it in code."""
        from .erp.fast import fast_answer

        hosts: dict[str, Host] = {}

        def call(name: str, args: dict) -> tuple[bool, str]:
            svc = service_by_id(name.split("__")[0])
            host = hosts.setdefault(svc.id, specialist_host(toolbox, svc, read_only))
            if cb.on_working:
                cb.on_working("Reading the ledger" if svc.id == "accounts" else "Reading sales")
            out = host.call_tool(name, args)
            return out.ok, out.text

        try:
            got = fast_answer(task, call)
        except Exception:  # noqa: BLE001 - any trouble: let the model-driven specialist handle it
            return None
        if got is None:
            return None
        agent_id, reply = got
        trail.append(agent_id)
        step = Step(f"{service_by_id(agent_id).label} answered", ok=True)
        if cb.on_agent:
            cb.on_agent(agent_id)
        if cb.on_step:
            cb.on_step(step)
        if cb.on_delta:
            cb.on_delta(reply)
        return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=[step]), trail)

    def preroute() -> AgentResult | None:
        """Place the task by keyword (agent/erp/orchestrator.py) and run those specialists directly, one after
        the other (a local model serves one request at a time anyway). The guide model only merges several
        answers; one successful answer is relayed as it is. None = the task could not be placed (for example a
        follow-up such as "and for Demo UK?"): the guide model, which sees the whole conversation, takes over."""
        from .erp.orchestrator import plan

        task = next((m["content"] for m in reversed(history) if m.get("role") == "user" and isinstance(m.get("content"), str)), "")
        routed = plan(task)
        if routed.fallback:
            return None
        if cb.on_agent:
            cb.on_agent(CONCIERGE_ID)
        quick = _quick_answer(task)
        if quick is not None:
            return quick
        answers: list[tuple[Service, Outcome]] = []
        steps: list[Step] = []
        for a in routed.assignments:
            svc = service_by_id(a.module)
            out = run_specialist(svc, a.request)
            step = Step(f"{svc.label} answered", ok=out.ok, error="" if out.ok else out.text[:300])
            steps.append(step)
            if cb.on_step:
                cb.on_step(step)
            answers.append((svc, out))
        if len(answers) == 1 and answers[0][1].ok:
            reply = answers[0][1].text
            if cb.on_delta:
                cb.on_delta(reply)
            return AgentResult(CONCIERGE_ID, LoopResult(reply=reply, steps=steps), trail)
        digest = "\n\n".join(f"## {svc.label}\n{out.text}" for svc, out in answers)
        earlier = history[:-1] if history and history[-1].get("role") == "user" else history
        merged = run_loop(
            turn,
            LoopOptions(
                system=system_prompt(concierge_role(), memories, read_only, today),
                history=[
                    *earlier,
                    {
                        "role": "user",
                        "content": task + "\n\n---\nAnswers from the module agents you asked:\n\n" + digest
                        + "\n\nWrite one clear reply to my request from these answers. Keep their numbers, currencies "
                        "and dates exactly. If one of them could not answer, say so.",
                    },
                ],
                host=Host(),
                max_steps=1,  # one model turn, no tools: the answers are already in hand
                max_calls=0,
                on_delta=cb.on_delta,
                on_discard=cb.on_discard,
                should_stop=cb.should_stop,
            ),
        )
        merged.steps = steps + merged.steps
        return AgentResult(CONCIERGE_ID, merged, trail)

    if agent == CONCIERGE_ID and preroute_enabled():
        routed_result = preroute()
        if routed_result is not None:
            return routed_result

    if agent == CONCIERGE_ID:
        host: Host = concierge_host(toolbox, run_specialist, read_only)
        role = concierge_role()
        steps_default, calls_default = 8, 12
    else:
        svc = service_by_id(agent)
        if svc is None:
            raise ValueError(f"Unknown agent {agent!r}. Choose one of: {', '.join(agent_ids())}.")
        host = specialist_host(toolbox, svc, read_only)
        role = svc.role
        steps_default, calls_default = 12, 40
        if cb.on_agent:
            cb.on_agent(svc.id)
    if agent == CONCIERGE_ID and cb.on_agent:
        cb.on_agent(CONCIERGE_ID)

    result = run_loop(
        turn,
        LoopOptions(
            system=system_prompt(role, memories, read_only, today),
            history=history,
            host=host,
            max_steps=max_steps or steps_default,
            max_calls=max_calls or calls_default,
            on_delta=cb.on_delta,
            on_working=cb.on_working,
            on_step=cb.on_step,
            on_discard=cb.on_discard,
            should_stop=cb.should_stop,
        ),
    )
    return AgentResult(agent=agent, result=result, trail=trail)
