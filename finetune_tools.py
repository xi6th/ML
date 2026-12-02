"""LoRA fine-tune of Qwen2.5 to call Daymark's tools (step 4): reads data/daymark/train.jsonl and val.jsonl
(build_tool_data.py) and saves an adapter that api.py / chat_completions.py can serve.

What makes it fit a CPU:

* loss only on what the model must write: the tool-call turns and the answers after tool results (the system
  prompt, tool list, user request and tool result are context, masked with -100);
* gradient checkpointing, and the language-model head is applied only at those target positions, not at every one of
  ~2,200 tokens (it is 15% of the compute and gigabytes of logits);
* a wall-clock budget (--max-minutes) and resume (--resume): the run saves a checkpoint at every evaluation, so an
  interruption, a Docker restart or the budget ending loses at most the steps since the last one.

Usage:
    python finetune_tools.py --max-minutes 420
    python finetune_tools.py --resume                      # continue an interrupted run
The best-by-validation-loss adapter is saved to checkpoints/tools_lora_best (with distill_meta.json, which
api.py reads), the latest to checkpoints/tools_lora. Evaluate it with: python eval_tools.py --variants base,tools
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import tool_calling as tc

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "daymark"
ASSISTANT_START, TURN_END = "<|im_start|>assistant\n", "<|im_end|>"


# --------------------------------------------------------------------------- encoding with the loss mask


def assistant_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the assistant's turns, from just after 'assistant\\n' to the end of '<|im_end|>'."""
    spans, pos = [], 0
    while True:
        i = text.find(ASSISTANT_START, pos)
        if i == -1:
            return spans
        start = i + len(ASSISTANT_START)
        end = text.find(TURN_END, start)
        if end == -1:
            return spans
        spans.append((start, end + len(TURN_END)))
        pos = end + len(TURN_END)


def encode(tokenizer, example: dict, max_length: int) -> dict:
    """{input_ids, labels, truncated}: labels are the token ids inside the assistant's turns and -100 elsewhere."""
    tools = tc.compact_tools(tc.agent_tool_defs(example["agent"]))
    text = tokenizer.apply_chat_template(example["messages"], tools=tools, tokenize=False)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = assistant_spans(text)
    ids, labels = [], []
    for tid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
        ids.append(tid)
        labels.append(tid if any(s <= a and b <= e for s, e in spans) else -100)
    truncated = len(ids) > max_length
    return {"input_ids": ids[:max_length], "labels": labels[:max_length], "truncated": truncated}


def load_split(path: Path, tokenizer, max_length: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    out = [encode(tokenizer, r, max_length) | {"kind": r["kind"], "agent": r["agent"]} for r in rows]
    cut = sum(1 for e in out if e["truncated"])
    if cut:
        print(f"warning: {cut} examples were longer than {max_length} tokens and were cut", flush=True)
    return out


# --------------------------------------------------------------------------- the loss


def seq_loss(model, ids, labels):
    """(summed cross-entropy over the target tokens, their count) for one sequence. `model` is the PEFT-wrapped
    Qwen2ForCausalLM; the head runs only where there is a target."""
    import torch
    import torch.nn.functional as F

    causal = model.base_model.model
    hidden = causal.model(input_ids=ids[None], attention_mask=torch.ones_like(ids)[None]).last_hidden_state[0]
    targets = labels[1:]
    keep = targets != -100
    logits = causal.lm_head(hidden[:-1][keep])
    return F.cross_entropy(logits, targets[keep], reduction="sum"), int(keep.sum())


def val_loss(model, examples: list[dict]) -> float:
    import torch

    model.train(False)
    total, count = 0.0, 0
    with torch.no_grad():
        for e in examples:
            s, n = seq_loss(model, torch.tensor(e["input_ids"]), torch.tensor(e["labels"]))
            total, count = total + s.item(), count + n
    model.train(True)
    return total / max(count, 1)


def lr_at(step: int, total: int, base: float, warmup: int) -> float:
    if step <= warmup:
        return base * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


# --------------------------------------------------------------------------- saving


def save(model, out: Path, meta: dict, state: dict | None = None) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    (out / "distill_meta.json").write_text(json.dumps(meta, indent=1), "utf-8")
    if state is not None:
        torch.save(state, out / "state.pt")


# --------------------------------------------------------------------------- the run


def train(args) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    data = Path(args.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_set = load_split(data / "train.jsonl", tokenizer, args.max_length)
    val_set = load_split(data / "val.jsonl", tokenizer, args.max_length)
    val_set = random.Random(args.seed).sample(val_set, min(args.val_limit, len(val_set)))
    if args.max_examples:
        train_set = train_set[: args.max_examples]
    print(f"train {len(train_set)} examples ({sum(len(e['input_ids']) for e in train_set):,} tokens), val {len(val_set)} (of the file's)", flush=True)

    out, best_out = Path(args.out), Path(args.best_out)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    base.config.use_cache = False
    state = None
    if args.resume and (out / "state.pt").exists():
        model = PeftModel.from_pretrained(base, out, is_trainable=True)
        state = torch.load(out / "state.pt", weights_only=False)
        print(f"resuming from step {state['step']}", flush=True)
    else:
        cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(base, cfg)
    model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in trainable):,}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(train_set) / args.grad_accum)
    total_steps = args.max_steps or steps_per_epoch * args.epochs
    step, best, spent = 0, float("inf"), 0.0
    if state:
        opt.load_state_dict(state["optimizer"])
        step, best, spent = state["step"], state["best_val"], state["train_seconds"]
    order = []
    for epoch in range(math.ceil(total_steps * args.grad_accum / len(train_set)) + 1):  # enough epochs for every step asked for
        # a fixed shuffled order per epoch, so a resume sees the same data
        idx = list(range(len(train_set)))
        random.Random(args.seed + epoch).shuffle(idx)
        order += idx
    meta = {"base_model": args.model, "data": "data/daymark (build_tool_data.py)", "rank": args.rank, "lr": args.lr}
    started, tokens_seen = time.time(), 0
    stopped_by_budget = False

    while step < total_steps:
        step += 1
        window = [train_set[i] for i in order[(step - 1) * args.grad_accum: step * args.grad_accum]]
        if not window:
            break
        n_targets = max(sum(sum(1 for t in e["labels"][1:] if t != -100) for e in window), 1)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total_steps, args.lr, args.warmup)
        loss_sum = 0.0
        t0 = time.time()
        for e in window:
            s, _ = seq_loss(model, torch.tensor(e["input_ids"]), torch.tensor(e["labels"]))
            (s / n_targets).backward()
            loss_sum += s.item()
            tokens_seen += len(e["input_ids"])
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        spent_now = spent + time.time() - started
        speed = sum(len(e["input_ids"]) for e in window) / (time.time() - t0)
        eta = (total_steps - step) * (time.time() - t0) / 60
        print(f"step {step:>4}/{total_steps} | train_loss {loss_sum / n_targets:.4f} | lr {opt.param_groups[0]['lr']:.2e} | {speed:.1f} tok/s | {spent_now / 3600:.2f}h | eta {eta:.0f} min", flush=True)

        over_budget = args.max_minutes and spent_now > args.max_minutes * 60
        if step % args.eval_every == 0 or step == total_steps or over_budget:
            v = val_loss(model, val_set)
            improved = v < best
            best = min(best, v)
            print(f"step {step:>4} | VAL_LOSS {v:.4f}{'  (best)' if improved else ''} | best {best:.4f}", flush=True)
            snapshot = {"step": step, "optimizer": opt.state_dict(), "best_val": best, "train_seconds": spent_now}
            save(model, out, meta | {"val_loss": v, "step": step}, snapshot)
            if improved:
                save(model, best_out, meta | {"val_loss": v, "step": step})
        if over_budget:
            stopped_by_budget = True
            print(f"time budget of {args.max_minutes} min reached: stopping (resume with --resume)", flush=True)
            break
    return {"step": step, "best_val": best, "stopped_by_budget": stopped_by_budget}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data-dir", default=str(DATA))
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "tools_lora"))
    ap.add_argument("--best-out", default=str(ROOT / "checkpoints" / "tools_lora_best"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (default: the epochs)")
    ap.add_argument("--max-examples", type=int, default=0, help="use only the first N training examples (smoke runs)")
    ap.add_argument("--grad-accum", type=int, default=8, help="sequences per optimizer step (the micro-batch is one sequence)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=3400)
    ap.add_argument("--eval-every", type=int, default=10, help="optimizer steps between validation runs (each saves a checkpoint)")
    ap.add_argument("--val-limit", type=int, default=16, help="validate on this many validation examples (each costs ~20 s)")
    ap.add_argument("--max-minutes", type=float, default=420, help="wall-clock training budget; 0 = none")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    result = train(args)
    print(f"done: {result}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
