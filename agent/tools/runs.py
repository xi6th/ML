"""The runs tools: checkpoints and training logs (read-only)."""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from ..tool import Args, Def, Server, ToolError, integer, P, string
from .context import Context

# "step   450 | train_loss 0.1523 | val_loss 1.6584 | 18742.7s" (val_loss is optional)
STEP_LINE = re.compile(r"step\s+(\d+)\s*\|\s*train_loss\s+([\d.]+)(?:\s*\|\s*val_loss\s+([\d.]+))?(?:\s*\|\s*([\d.]+)s)?", re.I)


def _dir_size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text("utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def runs(ctx: Context) -> Server:
    def log_paths() -> list[Path]:
        found = sorted(ctx.root.glob("*.log")) + sorted((ctx.root / "data").glob("*.log"))
        return [p for p in found if p.is_file()]

    def list_checkpoints(a: Args):
        folder = ctx.root / "checkpoints"
        if not folder.is_dir():
            raise ToolError("There is no checkpoints folder in the project.")
        out = []
        for entry in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
            item: dict = {"name": entry.name, "modified": datetime.fromtimestamp(entry.stat().st_mtime).strftime("%Y-%m-%d")}
            if entry.is_dir():
                item["kind"] = "folder"
                item["megabytes"] = round(_dir_size(entry) / 1e6, 1)
                adapter, meta = _json(entry / "adapter_config.json"), _json(entry / "distill_meta.json")
                if adapter:
                    item["kind"] = "LoRA adapter"
                    item["base_model"] = adapter.get("base_model_name_or_path")
                    item["lora_rank"], item["lora_alpha"] = adapter.get("r"), adapter.get("lora_alpha")
                if meta:
                    item["best_val_loss"], item["best_step"] = meta.get("val_loss"), meta.get("step")
            else:
                item["kind"] = entry.suffix.lstrip(".") or "file"
                item["megabytes"] = round(entry.stat().st_size / 1e6, 1)
            out.append(item)
        return out

    def list_logs(a: Args):
        return [{"log": ctx.rel(p), "kilobytes": round(p.stat().st_size / 1e3, 1), "modified": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")} for p in log_paths()]

    def _log(name: str) -> Path:
        path = ctx.safe_path(name)
        if path.suffix != ".log" or not path.is_file():
            raise ToolError(f"{name} is not a log file. Use runs__list_logs to see the logs.")
        return path

    def read_log(a: Args):
        path = _log(a.str("log"))
        n = a.int("tail_lines", 40)
        lines = path.read_text("utf-8", "replace").splitlines()
        shown = lines[-n:]
        head = f"{ctx.rel(path)}: last {len(shown)} of {len(lines)} lines\n"
        return head + "\n".join(line[:300] for line in shown)

    def summarize_training(a: Args):
        path = _log(a.str("log"))
        points, other = [], []
        for line in path.read_text("utf-8", "replace").splitlines():
            m = STEP_LINE.search(line)
            if m:
                points.append((int(m[1]), float(m[2]), float(m[3]) if m[3] else None, float(m[4]) if m[4] else None))
            elif line.strip():
                other.append(line.strip()[:200])
        if not points:
            return {"log": ctx.rel(path), "steps_found": 0, "note": "No 'step N | train_loss X' lines. Use runs__read_log to read it as text.", "first_lines": other[:5]}
        with_val = [p for p in points if p[2] is not None]
        out: dict = {
            "log": ctx.rel(path),
            "steps_found": len(points),
            "first_step": points[0][0],
            "last_step": points[-1][0],
            "last_train_loss": points[-1][1],
            "header": other[:4],
            "closing_line": other[-1] if other else "",
        }
        if points[-1][3] is not None:
            out["elapsed_hours"] = round(points[-1][3] / 3600, 2)
        if with_val:
            best = min(with_val, key=lambda p: p[2])
            last = with_val[-1]
            out.update(best_val_loss=best[2], best_val_step=best[0], last_val_loss=last[2])
            if last[2] > best[2] * 1.1:
                out["overfitting_hint"] = (
                    f"Validation loss ended {round((last[2] / best[2] - 1) * 100)}% above its best (step {best[0]}), "
                    f"while training loss kept falling to {last[1]}: the model likely overfit after step {best[0]}."
                )
        return out

    return Server(
        name="ml-runs",
        instructions="Training runs of the Machine Learning project: checkpoints (LoRA adapters and model files) and the training logs. Read-only.",
        tools=(
            Def("list_checkpoints", "Every checkpoint with its kind, size and date; for LoRA adapters also the base model, rank and best validation loss.", list_checkpoints),
            Def("list_logs", "The training and data-preparation logs of the project, with sizes and dates.", list_logs),
            Def("read_log", "Read the last lines of a log file.", read_log,
                input=(P("log", string().at_least(1).describe("Log path from list_logs, e.g. distill_train_full.log")), P("tail_lines", integer().at_least(1).at_most(200).opt()))),
            Def("summarize_training", "Parse a training log's 'step | train_loss | val_loss' lines into the first and last step, best validation loss, and an overfitting hint.", summarize_training,
                input=(P("log", string().at_least(1).describe("Log path from list_logs")),)),
        ),
    )
