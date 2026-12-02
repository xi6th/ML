"""Every feature's tools: `registry(ctx)` is the one list both the agents and the MCP servers serve."""
from __future__ import annotations

from ..profile import active_profile
from ..tool import Server
from .context import Context
from .data import data
from .memory import MemoryStore, memory
from .project import project
from .runs import runs

# The features, in the order they are listed everywhere.
NAMES = ("project", "runs", "data", "memory")


def registry(ctx: Context | None = None) -> dict[str, Server]:
    """The tool servers of the active profile: the project's (default) or the ERP modules' (AGENT_PROFILE=erp).
    Shared memory is in both; the ERP profile has no file access to the project."""
    ctx = ctx or Context.default()
    if active_profile() == "erp":
        from ..erp.modules import build_servers

        return {**build_servers(), "memory": memory(ctx)}
    return {"project": project(ctx), "runs": runs(ctx), "data": data(ctx), "memory": memory(ctx)}


__all__ = ["Context", "MemoryStore", "NAMES", "registry"]
