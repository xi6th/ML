"""LoRA-fine-tunes a pretrained Hugging Face causal LM (default: distilgpt2) on
data/corpus.txt, instead of training a transformer from scratch (see train.py /
train_jax.py). Only the small LoRA adapter matrices are trained; the base
model's weights stay frozen, which keeps memory/compute low and avoids
catastrophically overfitting the pretrained model to our repetitive synthetic
corpus.

Usage:
    python finetune_hf.py --max-steps 200
    python finetune_hf.py --model-name distilgpt2 --out checkpoints/hf_lora
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_batch(token_ids: torch.Tensor, block_size: int, batch_size: int):
    ix = torch.randint(len(token_ids) - block_size - 1, (batch_size,))
    x = torch.stack([token_ids[i:i + block_size] for i in ix])
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default="distilgpt2")
    parser.add_argument("--corpus", default="../transformer-from-scratch/data/corpus.txt")
    parser.add_argument("--corpus-chars", type=int, default=1_000_000, help="Only tokenize the first N characters (keeps fine-tuning fast on CPU)")
    parser.add_argument("--out", default="checkpoints/hf_lora")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    text = Path(args.corpus).read_text(encoding="utf-8")[: args.corpus_chars]
    token_ids = torch.tensor(tokenizer(text)["input_ids"], dtype=torch.long)
    print(f"corpus: {len(text):,} chars -> {len(token_ids):,} tokens (base vocab {tokenizer.vocab_size:,})")

    model = AutoModelForCausalLM.from_pretrained(args.model_name).to(device)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["c_attn"],  # GPT-2's fused QKV projection
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    running_loss = 0.0
    for step in range(args.max_steps):
        x = get_batch(token_ids, args.block_size, args.batch_size).to(device)
        loss = model(input_ids=x, labels=x).loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            avg_loss = running_loss / (args.eval_interval if step > 0 else 1)
            running_loss = 0.0
            elapsed = time.time() - t0
            print(f"step {step:5d} | loss {avg_loss:.4f} | {elapsed:.1f}s")
            model.save_pretrained(out_path)

    (out_path / "finetune_meta.json").write_text(json.dumps({"base_model": args.model_name}))
    print(f"done. LoRA adapter saved to {out_path}")


if __name__ == "__main__":
    main()
