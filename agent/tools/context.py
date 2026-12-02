"""What the tools work in: the project root, and where the agents keep their memory.

Every path an agent supplies goes through `safe_path`, which keeps it inside the project and away from
secrets (`.env` holds a Hugging Face token) and from the environments and the 50 GB Wikipedia dump.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..tool import ToolError

# Names no tool may read, list or search, at any depth.
DENIED_NAMES = frozenset(
    {".env", ".git", ".venv", ".venv-old", "__pycache__", ".pytest_cache", "node_modules", "state",
     ".netrc", "id_rsa", "id_ed25519", "credentials.json", "secrets.json"}
)
DENIED_SUFFIXES = (".pem", ".key", ".pt", ".pth", ".safetensors", ".msgpack", ".db", ".npy", ".npz", ".wav", ".mp3")
# Directories the file tools skip (huge, or not source): reachable only through the purpose-built data tools.
SKIPPED_DIRS = ("data/wikipedia",)


@dataclass(frozen=True)
class Context:
    root: Path
    state_dir: Path

    @staticmethod
    def default() -> "Context":
        root = Path(os.environ.get("AGENT_PROJECT_ROOT") or Path(__file__).resolve().parents[2]).resolve()
        state = Path(os.environ.get("AGENT_STATE_DIR") or root / "agent" / "state").resolve()
        return Context(root, state)

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def is_denied(self, path: Path) -> bool:
        """True for anything inside the project an agent must not read."""
        try:
            rel = path.resolve().relative_to(self.root)
        except ValueError:
            return True
        parts = rel.parts
        if any(p in DENIED_NAMES or p.startswith(".env") for p in parts):
            return True
        if path.suffix.lower() in DENIED_SUFFIXES:
            return True
        posix = rel.as_posix()
        return any(posix == d or posix.startswith(d + "/") for d in SKIPPED_DIRS)

    def safe_path(self, rel: str, must_exist: bool = True) -> Path:
        """Resolve an agent-supplied relative path inside the project, or raise a ToolError the model can read."""
        rel = (rel or ".").strip()
        if rel.startswith(("/", "~")) or ".." in Path(rel).parts:
            raise ToolError("Paths are relative to the project root and cannot leave it.")
        path = (self.root / rel).resolve()  # resolves symlinks too, so a link cannot point outside
        if self.is_denied(path):
            raise ToolError(f"{rel} is not available to the agents (secrets, environments, binaries and the Wikipedia dump).")
        if must_exist and not path.exists():
            raise ToolError(f"{rel} does not exist. Use project__list_files to see what is there.")
        return path
