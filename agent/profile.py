"""Which set of agents this process serves: the project's own (`ml`, the default) or the ERP's (`erp`).

    AGENT_PROFILE=ml    (default) guide + runs / data / code, over the project's files, runs and datasets
    AGENT_PROFILE=erp   guide + one specialist per ERPNext module, over a read-only ERPNext database

Read at call time, not at import, so tests and tools can switch it with the environment.
"""
from __future__ import annotations

import os

PROFILES = ("ml", "erp")


def active_profile() -> str:
    raw = (os.environ.get("AGENT_PROFILE") or "ml").strip().lower()
    if raw not in PROFILES:
        raise ValueError(f"AGENT_PROFILE must be one of {', '.join(PROFILES)}, not {raw!r}.")
    return raw
