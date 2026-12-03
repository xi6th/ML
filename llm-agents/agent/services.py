"""The agents, their roles and permissions (Daymark's `internal/ai/services.go`).

A service is one specialist: the features it may change (`write`) and only read (`read`), and its role.
The guide has no data tools of its own: it asks the specialists with ask_* tools, which is how a request
that touches several areas gets answered. This text is read by the models.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .host import Entry, Host, Outcome, Toolbox, func_def
from .profile import active_profile
from .tool import string


@dataclass(frozen=True)
class Service:
    id: str
    label: str
    feature: str  # what it covers, in a few words (used in the guide's ask_* descriptions)
    write: tuple[str, ...]
    read: tuple[str, ...]
    role: str


SERVICES: tuple[Service, ...] = (
    Service(
        "runs",
        "Runs",
        "training runs, checkpoints and logs",
        write=(),
        read=("runs", "project"),
        role=(
            "Runs, the training agent: explain what has been trained and how it went. List checkpoints and the "
            "adapters in them (base model, LoRA rank, best validation loss), read training logs, and summarise a "
            "run with numbers: first and last step, best validation loss and when it happened, and whether the "
            "gap between training and validation loss suggests overfitting. Always read the log or checkpoint "
            "before you answer; never guess a loss value."
        ),
    ),
    Service(
        "data",
        "Corpus",
        "datasets, the distillation Q&A data and the Wikipedia index",
        write=(),
        read=("data", "project"),
        role=(
            "Corpus, the data agent: describe the project's datasets (the teacher-generated Q&A pairs used for distillation, "
            "the training corpus, the voice samples) and look things up in the Wikipedia index. Report real "
            "counts and lengths from the tools, show a few examples when the user wants a feel for the data, "
            "and point out gaps (for example question types the data never shows). The Wikipedia dump is huge: "
            "use wiki_lookup for an exact article title, do not try to read it."
        ),
    ),
    Service(
        "code",
        "Source",
        "the project's source code",
        write=(),
        read=("project",),
        role=(
            "Source, the code agent: find and explain the project's code. Search before you read, read only the "
            "lines you need, and answer with file paths and line numbers. Explain how pieces fit (api.py serves "
            "the distilled model, finetune_distill.py trains it, local_llm.py is the CLI chat), and say clearly "
            "when something is not in the code. You cannot edit files."
        ),
    ),
)

CONCIERGE_ID = "concierge"
CONCIERGE_LABEL = "Guide"
CONCIERGE_ROLE = (
    "Guide, who knows the whole project. You have no data tools yourself: you ask the specialist agents with the "
    "ask_* tools (one per area). Send each a complete, self-contained request, because they cannot see this "
    "conversation. Call several in one go when the parts are independent, then combine their answers into one "
    "clear reply for the user, keeping their numbers and file names exactly. If a request is about one area, ask "
    "that specialist and relay the answer. You may answer directly only for greetings and questions about what "
    "the team can do."
)


ERP_CONCIERGE_ROLE = (
    "Guide, who knows the whole ERP. You have no data tools yourself: you ask the module agents with the ask_* "
    "tools (one per ERPNext module: accounts, selling, buying, stock, hr, projects, crm, assets, manufacturing). "
    "Send each a complete, self-contained request that names the company, because they cannot see this "
    "conversation. Call several in one go when the parts are independent, then combine their answers into one "
    "clear reply, keeping their numbers, currencies and dates exactly. If a request is about one module, ask "
    "that agent and relay the answer. If a company is needed and the user did not say which, ask the user. You "
    "may answer directly only for greetings and questions about what the team can do. Never say you cannot look "
    "something up before you have asked a module agent: questions about companies, accounts, ledgers, cash, "
    "receivables and payables belong to accounts, which can list the companies. Nothing here can create "
    "or change ERP data."
)


def erp_services() -> tuple[Service, ...]:
    """One read-only specialist per ERPNext module (agent/erp/modules.py)."""
    from .erp.modules import MODULES

    return tuple(Service(m.id, m.label, m.feature, write=(), read=(m.id,), role=m.role) for m in MODULES)


def services() -> tuple[Service, ...]:
    """The specialists of the active profile (AGENT_PROFILE): the project's own, or the ERP's."""
    return erp_services() if active_profile() == "erp" else SERVICES


def concierge_role() -> str:
    return ERP_CONCIERGE_ROLE if active_profile() == "erp" else CONCIERGE_ROLE


def service_by_id(service_id: str) -> Service | None:
    return next((s for s in services() if s.id == service_id), None)


def specialist_host(toolbox: Toolbox, service: Service, read_only: bool = False) -> Host:
    """A specialist's tools: its features plus the shared memory."""
    host = toolbox.tools_for(service.write, service.read, read_only)
    return host.merge(toolbox.tools_for(("memory",), (), read_only))


def concierge_host(
    toolbox: Toolbox,
    run_service: Callable[[Service, str], Outcome],
    read_only: bool = False,
) -> Host:
    """The guide's tools: one ask_* tool per specialist, plus the shared memory."""
    host = Host()
    request = {"request": string().describe("A complete, self-contained request, with every detail the specialist needs.").at_least(1)}
    for svc in services():
        name = f"ask_{svc.id}"
        params = {"type": "object", "properties": {k: v.to_json() for k, v in request.items()}, "required": ["request"]}
        host.defs.append(func_def(name, f"Ask {svc.label}, the agent for {svc.feature}. {svc.role.split(':')[0]}.", params))
        host.index[name] = Entry(run=_ask(svc, run_service), feature="agents")
    host.describe = _describe_ask
    return host.merge(toolbox.tools_for(("memory",), (), read_only))


def _ask(svc: Service, run_service: Callable[[Service, str], Outcome]) -> Callable[[dict], Outcome]:
    def run(args: dict) -> Outcome:
        text = args.get("request")
        if not isinstance(text, str) or not text.strip():
            return Outcome(False, "Send a complete request as the 'request' argument.")
        return run_service(svc, text.strip())

    return run


def _describe_ask(name: str, args, done: bool) -> str:
    from .loop import describe_call

    svc = service_by_id(name.removeprefix("ask_")) if name.startswith("ask_") else None
    if svc is None:
        return describe_call(name, args, done)
    return f"{svc.label} {'answered' if done else 'is on it'}"
