"""Does the model call Daymark's tools correctly? Runs the hand-written cases in data/daymark/eval_cases.json
through the base model and each adapter, with the same compact prompts the server uses, and scores:

    call      the model made a tool call when one was expected
    tool      the first call is an acceptable tool
    valid     its arguments pass Daymark's REAL schema (what the tool would accept)
    args      the arguments mean what the request said (title/date/status... see eval_cases.json)
    all       tool + valid + args: the request would have worked
    no-tool   (cases that expect no tool) the model answered in text
    followup  after a canned tool result, the model wrote an answer and did not call again

Usage (stop other model processes first: one 1.5B float32 model needs ~6.3 GB of RAM):
    python eval_tools.py --variants base,distilled
    python eval_tools.py --variants base,tools --adapter-tools checkpoints/tools_lora_best
Results are saved after every case to data/daymark/eval_results_<variant>.json, and a rerun resumes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import tool_calling as tc

ROOT = Path(__file__).resolve().parent
DEFAULT_CASES = ROOT / "data" / "daymark" / "eval_cases.json"
DEFAULT_OUT = ROOT / "data" / "daymark"


# --------------------------------------------------------------------------- matching and scoring (pure)


def matches(expected: Any, actual: Any) -> bool:
    """A plain value must equal; {contains}, {in}, {len}, {any_item} are the loose matchers."""
    if isinstance(expected, dict) and set(expected) <= {"contains", "in", "len", "any_item"} and expected:
        if "contains" in expected:
            return isinstance(actual, str) and expected["contains"].lower() in actual.lower()
        if "in" in expected:
            return actual in expected["in"]
        if "len" in expected:
            return isinstance(actual, list) and len(actual) == expected["len"]
        if "any_item" in expected:
            want = expected["any_item"]
            return isinstance(actual, list) and any(isinstance(it, dict) and all(matches(v, it.get(k)) for k, v in want.items()) for it in actual)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and abs(actual - expected) < 1e-9
    return expected == actual


def messages_for(case: dict, today: str) -> list[dict]:
    return [{"role": "system", "content": tc.build_system(case["agent"], today)}, {"role": "user", "content": case["user"]}]


def score_case(case: dict, text: str) -> dict:
    """Score one generated answer."""
    content, calls = tc.parse_tool_calls(text)
    expected = case["tool"]
    out: dict = {"text": text, "calls": calls}
    if expected is None:
        out["no_tool"] = not calls
        out["all"] = not calls
        return out
    acceptable = expected if isinstance(expected, list) else [expected]
    out["call"] = bool(calls)
    first = calls[0] if calls else None
    offered = {t["function"]["name"]: t["function"]["parameters"] for t in tc.agent_tool_defs(case["agent"])}
    schema = offered.get(first["name"]) if first else None
    if first:  # the server repairs a call (tool name and arguments) before returning it, so that is what is scored
        out["raw_valid"] = bool(schema) and not tc.validate_args(schema, first["arguments"])
        first = tc.repair_call(first, offered)
        schema = offered.get(first["name"])
        out["calls"] = [first] + calls[1:]
    out["tool"] = bool(first and first["name"] in acceptable)
    out["errors"] = tc.validate_args(schema, first["arguments"]) if schema else (["unknown tool"] if first else ["no call"])
    out["valid"] = bool(first and schema and not out["errors"])
    out["args"] = bool(out["tool"] and all(matches(v, first["arguments"].get(k)) for k, v in case.get("args", {}).items()))
    out["all"] = out["tool"] and out["valid"] and out["args"]
    return out


def followup_messages(case: dict, today: str, call: dict) -> list[dict]:
    return messages_for(case, today) + [
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]},
        {"role": "tool", "content": case["result"]},
    ]


def score_followup(text: str) -> bool:
    content, calls = tc.parse_tool_calls(text)
    return not calls and len(content.strip()) >= 8 and "<tool_call>" not in text


def evaluate(cases: list[dict], today: str, generate: Callable[[list[dict], list[dict]], str], done: dict | None = None, on_case: Callable[[dict], None] | None = None) -> list[dict]:
    """Run every case. `generate(messages, tools) -> text`. `done` holds results from an earlier run."""
    results = []
    for case in cases:
        if done and case["id"] in done:
            results.append(done[case["id"]])
            continue
        started = time.time()
        tools = tc.compact_tools(tc.agent_tool_defs(case["agent"]))
        res = score_case(case, generate(messages_for(case, today), tools))
        if case.get("followup") and res.get("all"):
            res["followup"] = score_followup(generate(followup_messages(case, today, res["calls"][0]), tools))
        res.update(id=case["id"], agent=case["agent"], user=case["user"], seconds=round(time.time() - started, 1))
        results.append(res)
        if on_case:
            on_case(res)
    return results


def summarize(results: list[dict]) -> dict:
    tool_cases = [r for r in results if "call" in r]
    none_cases = [r for r in results if "no_tool" in r]
    follow = [r for r in results if "followup" in r]

    def rate(rows, key):
        return round(100 * sum(1 for r in rows if r.get(key)) / len(rows), 1) if rows else None

    by_agent = {}
    for a in sorted({r["agent"] for r in results}):
        rows = [r for r in results if r["agent"] == a]
        by_agent[a] = {"cases": len(rows), "all": rate(rows, "all")}
    return {
        "cases": len(results), "tool_cases": len(tool_cases), "no_tool_cases": len(none_cases),
        "call": rate(tool_cases, "call"), "tool": rate(tool_cases, "tool"), "valid": rate(tool_cases, "valid"), "raw_valid": rate(tool_cases, "raw_valid"),
        "args": rate(tool_cases, "args"), "all": rate(tool_cases, "all"), "no_tool": rate(none_cases, "no_tool"),
        "followup": rate(follow, "followup"), "followup_cases": len(follow),
        "overall": rate(results, "all"), "avg_seconds": round(sum(r["seconds"] for r in results) / len(results), 1) if results else None,
        "by_agent": by_agent,
    }


def format_table(summaries: dict[str, dict]) -> str:
    cols = [("call", "call"), ("tool", "tool"), ("valid", "valid"), ("args", "args"), ("all", "all"), ("no_tool", "no-tool"), ("followup", "followup"), ("overall", "OVERALL")]
    head = f"{'variant':<12}" + "".join(f"{label:>10}" for _, label in cols) + f"{'s/case':>9}"
    lines = [head, "-" * len(head)]
    for name, s in summaries.items():
        lines.append(f"{name:<12}" + "".join(f"{(str(s[k]) + '%') if s[k] is not None else '-':>10}" for k, _ in cols) + f"{s['avg_seconds']:>9}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the model (not unit-tested: it needs the real weights)


def _token_ids(encoding) -> list:
    try:
        return list(encoding["input_ids"])
    except (TypeError, KeyError, IndexError):
        pass
    return list(encoding.ids) if hasattr(encoding, "ids") else list(encoding)


def resolve_device(requested: str, cuda_available: bool) -> str:
    """"auto" is the GPU when there is one, else the CPU. Asking for cuda without one is an error, not a silent slow run."""
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise SystemExit("--device cuda was asked for but no GPU is available (in Colab: Runtime > Change runtime type > T4 GPU).")
    return requested


def load_model(model_name: str, adapters: dict[str, str], device: str = "cpu"):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # float32 on a CPU (what the numbers in eval_results_*.json were measured with); float16 on a GPU, where it is the fast, small choice
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
    first = True
    for name, path in adapters.items():
        if first:
            model = PeftModel.from_pretrained(model, path, adapter_name=name)
            first = False
        else:
            model.load_adapter(path, adapter_name=name)
    model.train(False)
    return model.to(device), tokenizer


def make_generate(model, tokenizer, variant: str, max_new_tokens: int):
    import torch

    def generate(messages: list[dict], tools: list[dict]) -> str:
        raw = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=True)
        ids = torch.tensor([_token_ids(raw)], dtype=torch.long).to(next(model.parameters()).device)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        with torch.no_grad():
            if variant == "base":
                if hasattr(model, "disable_adapter"):
                    with model.disable_adapter():
                        out = model.generate(ids, **kwargs)
                else:
                    out = model.generate(ids, **kwargs)
            else:
                model.set_adapter(variant)
                out = model.generate(ids, **kwargs)
        return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()

    return generate


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="base,distilled", help="comma list of: base, distilled, tools")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter-distilled", default=str(ROOT / "checkpoints" / "distill_lora_best"))
    ap.add_argument("--adapter-tools", default=str(ROOT / "checkpoints" / "tools_lora_best"))
    ap.add_argument("--cases", default=str(DEFAULT_CASES))
    ap.add_argument("--only", default="", help="comma list of case-id prefixes, e.g. wins,task-1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--fresh", action="store_true", help="ignore earlier results")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="auto = the GPU when there is one")
    args = ap.parse_args(argv)

    spec = json.loads(Path(args.cases).read_text("utf-8"))
    cases = spec["cases"]
    if args.only:
        prefixes = tuple(p.strip() for p in args.only.split(","))
        cases = [c for c in cases if c["id"].startswith(prefixes)]
    if args.limit:
        cases = cases[: args.limit]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    adapters = {}
    if "distilled" in variants:
        adapters["distilled"] = args.adapter_distilled
    if "tools" in variants:
        adapters["tools"] = args.adapter_tools
    for name, path in adapters.items():
        if not (Path(path) / "adapter_config.json").exists():
            print(f"adapter {name!r} not found at {path}", file=sys.stderr)
            return 2

    import torch

    device = resolve_device(args.device, torch.cuda.is_available())
    print(f"loading {args.model} + adapters {list(adapters)} on {device} ...", flush=True)
    model, tokenizer = load_model(args.model, adapters, device)
    out_dir = Path(args.out)
    summaries = {}
    for variant in variants:
        path = out_dir / f"eval_results_{variant}.json"
        done = {}
        if path.exists() and not args.fresh:
            done = {r["id"]: r for r in json.loads(path.read_text("utf-8")).get("results", [])}
        collected: list[dict] = list(done.values())

        def on_case(res: dict, variant=variant, path=path) -> None:
            collected.append(res)
            path.write_text(json.dumps({"variant": variant, "model": args.model, "results": collected}, indent=1, ensure_ascii=False), "utf-8")
            mark = "ok " if res.get("all") else "FAIL"
            print(f"[{variant}] {mark} {res['id']:<8} {res['seconds']:>5}s  {res['user'][:52]}", flush=True)

        results = evaluate(cases, spec["today"], make_generate(model, tokenizer, variant, args.max_new_tokens), done, on_case)
        path.write_text(json.dumps({"variant": variant, "model": args.model, "summary": summarize(results), "results": results}, indent=1, ensure_ascii=False), "utf-8")
        summaries[variant] = summarize(results)
    print("\n" + format_table(summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
