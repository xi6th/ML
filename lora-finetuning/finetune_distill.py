"""Fine-tunes a small local model (default Qwen2.5-1.5B-Instruct) via LoRA on
data/distill_qa.jsonl -- question/answer pairs written directly by Claude, with
no API call involved. This is knowledge distillation: a strong "teacher"
(Claude, generating text as part of the conversation) provides training
targets for the local "student" model, with zero paid inference cost.

Loss is masked to only the assistant's answer tokens (standard SFT practice)
so the model isn't trained to predict the questions themselves. A fraction
of the data (--val-fraction) is held out and never trained on, so train_loss
and val_loss can be compared to catch overfitting to phrasing rather than
genuine learning. The best-by-val-loss checkpoint is saved separately from
the latest checkpoint (--out vs --best-out) in case the final step isn't
the best-generalizing one.

Usage:
    python finetune_distill.py --max-steps 500
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def _token_ids(encoding) -> list:
    """apply_chat_template(tokenize=True) returns a BatchEncoding, a
    tokenizers.Encoding, or a plain list depending on the transformers
    version -- normalize to a flat list of ints."""
    try:
        return list(encoding["input_ids"])
    except (TypeError, KeyError, IndexError):
        pass
    if hasattr(encoding, "ids"):
        return list(encoding.ids)
    return list(encoding)


def load_examples(path, tokenizer, max_length):
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            messages = [
                {"role": "user", "content": item["question"]},
                {"role": "assistant", "content": item["answer"]},
            ]
            prompt_ids = _token_ids(tokenizer.apply_chat_template(messages[:1], add_generation_prompt=True, tokenize=True))
            full_ids = _token_ids(tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=True))
            full_ids = full_ids[:max_length]
            labels = list(full_ids)
            prompt_len = min(len(prompt_ids), len(full_ids))
            for i in range(prompt_len):
                labels[i] = -100
            examples.append({"question": item["question"], "input_ids": full_ids, "labels": labels})
    return examples


def compute_val_loss(model, examples, pad_id, batch_size, device):
    """Runs a no-grad pass over the held-out set, toggling train/eval mode
    around it so dropout etc. stay off only for this measurement."""
    model.eval()
    total_loss, total_examples = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start + batch_size]
            batch = [(e["input_ids"], e["labels"]) for e in chunk]
            input_ids, labels, attn = collate(batch, pad_id)
            input_ids, labels, attn = input_ids.to(device), labels.to(device), attn.to(device)
            loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
            total_loss += loss.item() * len(chunk)
            total_examples += len(chunk)
    model.train()
    return total_loss / total_examples


def collate(batch, pad_id):
    max_len = max(len(x[0]) for x in batch)
    input_ids, labels, attn = [], [], []
    for ids, lab in batch:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(attn, dtype=torch.long),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", default="data/distill_qa.jsonl")
    parser.add_argument("--out", default="checkpoints/distill_lora")
    parser.add_argument("--best-out", default="checkpoints/distill_lora_best")
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    examples = load_examples(args.data, tokenizer, args.max_length)
    print(f"loaded {len(examples)} Claude-generated Q&A examples from {args.data}")

    shuffled = list(examples)
    random.Random(args.seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * args.val_fraction))
    val_examples = shuffled[:n_val]
    train_examples = shuffled[n_val:]
    print(f"split into {len(train_examples)} train / {len(val_examples)} held-out validation examples")

    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32).to(device)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    # Trades recompute for memory: without this, CPU fp32 activations for the
    # full forward+backward graph through every frozen layer (needed so
    # gradients can reach the LoRA adapters) exceed available RAM and get
    # OOM-killed before the first step even completes.
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    best_out_path = Path(args.best_out)
    best_out_path.mkdir(parents=True, exist_ok=True)

    rng = torch.Generator().manual_seed(args.seed)
    pad_id = tokenizer.pad_token_id

    meta = {
        "base_model": args.model_name,
        "held_out_questions": [e["question"] for e in val_examples],
    }

    effective_batch = args.batch_size * args.grad_accum_steps
    print(f"micro-batch {args.batch_size} x {args.grad_accum_steps} grad-accum steps = effective batch {effective_batch}")

    t0 = time.time()
    running_loss = 0.0
    best_val_loss = float("inf")
    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum_steps):
            idx = torch.randint(0, len(train_examples), (args.batch_size,), generator=rng)
            batch = [(train_examples[i]["input_ids"], train_examples[i]["labels"]) for i in idx.tolist()]
            input_ids, labels, attn = collate(batch, pad_id)
            input_ids, labels, attn = input_ids.to(device), labels.to(device), attn.to(device)

            loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
            (loss / args.grad_accum_steps).backward()
            step_loss += loss.item() / args.grad_accum_steps
        optimizer.step()
        running_loss += step_loss

        if step % args.eval_interval == 0 or step == args.max_steps:
            avg_train_loss = running_loss / args.eval_interval
            running_loss = 0.0
            val_loss = compute_val_loss(model, val_examples, pad_id, args.batch_size, device)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train_loss {avg_train_loss:.4f} | val_loss {val_loss:.4f} | {elapsed:.1f}s")
            model.save_pretrained(out_path)
            tokenizer.save_pretrained(out_path)
            (out_path / "distill_meta.json").write_text(json.dumps(meta))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model.save_pretrained(best_out_path)
                tokenizer.save_pretrained(best_out_path)
                (best_out_path / "distill_meta.json").write_text(json.dumps({**meta, "val_loss": best_val_loss, "step": step}))

    print(f"done. latest LoRA adapter saved to {out_path}, best-by-val-loss ({best_val_loss:.4f}) saved to {best_out_path}")


if __name__ == "__main__":
    main()
