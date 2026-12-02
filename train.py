"""Trains the GPT model defined in model.py.

By default trains on the small synthetic data/corpus.txt, loaded whole into
memory. For large corpora (e.g. the Wikipedia dump prepared by
data/prepare_wikipedia.py), pass --train-bin/--val-bin/--tokenizer instead:
those files are memory-mapped, so RAM use stays flat regardless of corpus
size.

Usage:
    python train.py --max-iters 3000
    python train.py --corpus data/corpus.txt --out checkpoints/model.pt
    python train.py --train-bin data/wikipedia/train.bin --val-bin data/wikipedia/val.bin \\
        --tokenizer data/wikipedia/tokenizer.json --out checkpoints/wiki_model.pt

Interrupted runs can be continued with --resume-from <checkpoint>: architecture
and optimization schedule (n-layer, n-head, n-embd, dropout, block-size,
batch-size, max-iters, warmup-iters, max/min-lr, weight-decay, grad-clip, seed)
are restored from the checkpoint so training continues exactly where it left
off; only data paths (--train-bin/--val-bin/--tokenizer/--out) and reporting
cadence (--eval-interval/--eval-batches) are taken from the command line.
    python train.py --train-bin data/wikipedia/train.bin --val-bin data/wikipedia/val.bin \\
        --tokenizer data/wikipedia/tokenizer.json --out checkpoints/wiki_model.pt \\
        --resume-from checkpoints/wiki_model.pt
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import dtype_for, encode, load_tokenizer, train_tokenizer, vocab_size as tok_vocab_size


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: torch.device):
    ix = np.random.randint(0, len(data) - block_size - 1, size=batch_size)
    offsets = np.arange(block_size)
    x = torch.from_numpy(data[ix[:, None] + offsets[None, :]].astype(np.int64))
    y = torch.from_numpy(data[ix[:, None] + offsets[None, :] + 1].astype(np.int64))
    return x.to(device), y.to(device)


def load_data(args, out_path: Path):
    """Returns (train_data, val_data, tokenizer_path, vocab_size) as numpy arrays
    (memory-mapped for the streaming --train-bin/--val-bin path, in-RAM otherwise)."""
    if args.train_bin or args.val_bin:
        if not (args.train_bin and args.val_bin and args.tokenizer):
            raise SystemExit("--train-bin, --val-bin, and --tokenizer must all be given together")
        tok = load_tokenizer(args.tokenizer)
        dtype = dtype_for(tok)
        train_data = np.memmap(args.train_bin, dtype=dtype, mode="r")
        val_data = np.memmap(args.val_bin, dtype=dtype, mode="r")
        print(
            f"streaming corpus: train {len(train_data):,} tokens, val {len(val_data):,} tokens, "
            f"vocab size {tok_vocab_size(tok)}"
        )
        return train_data, val_data, args.tokenizer, tok_vocab_size(tok)

    text = Path(args.corpus).read_text(encoding="utf-8")
    if args.tokenizer and Path(args.tokenizer).exists():
        tok = load_tokenizer(args.tokenizer)
    else:
        tokenizer_path = args.tokenizer or str(out_path.with_name(out_path.stem + "_tokenizer.json"))
        tok = train_tokenizer([text], vocab_size=args.vocab_size, save_path=tokenizer_path)
        args.tokenizer = tokenizer_path
    data = encode(text, tok).astype(np.int64)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"corpus: {len(text):,} chars, {len(data):,} tokens, vocab size: {tok_vocab_size(tok)}")
    return train_data, val_data, args.tokenizer, tok_vocab_size(tok)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, num_batches, device):
    model.train(False)
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(num_batches)
        for i in range(num_batches):
            x, y = get_batch(data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[i] = loss.item()
        out[name] = losses.mean().item()
    model.train(True)
    return out


def get_lr(it, warmup_iters, lr_decay_iters, max_lr, min_lr):
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--train-bin", default=None, help="pre-tokenized train.bin from prepare_wikipedia.py")
    parser.add_argument("--val-bin", default=None, help="pre-tokenized val.bin from prepare_wikipedia.py")
    parser.add_argument("--tokenizer", default=None, help="tokenizer.json; required with --train-bin/--val-bin")
    parser.add_argument("--vocab-size", type=int, default=2000, help="BPE vocab size when auto-training a tokenizer from --corpus")
    parser.add_argument("--out", default="checkpoints/model.pt")
    parser.add_argument("--resume-from", default=None, help="checkpoint to resume from; restores model/optimizer state, iteration count, and training schedule")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-iters", type=int, default=3000)
    parser.add_argument("--warmup-iters", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_data, val_data, tokenizer_path, vsize = load_data(args, out_path)

    resume_ckpt = None
    if args.resume_from:
        resume_ckpt = torch.load(args.resume_from, map_location=device, weights_only=False)
        restore_keys = [
            "n_layer", "n_head", "n_embd", "dropout", "block_size", "batch_size",
            "max_iters", "warmup_iters", "max_lr", "min_lr", "weight_decay", "grad_clip", "seed",
        ]
        for k in restore_keys:
            setattr(args, k, resume_ckpt["args"][k])
        config = resume_ckpt["config"]
        print(
            f"resuming from {args.resume_from}: restored architecture and schedule "
            f"from checkpoint, continuing at iter {resume_ckpt['iter'] + 1}"
        )
    else:
        config = GPTConfig(
            vocab_size=vsize,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )
    model = GPT(config).to(device)
    print(f"model parameters: {model.num_params():,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    start_iter = 0
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        start_iter = resume_ckpt["iter"] + 1

    if start_iter >= args.max_iters:
        print(f"already at iter {start_iter} >= max-iters {args.max_iters}, nothing to do")
        return

    t0 = time.time()
    for it in range(start_iter, args.max_iters):
        lr = get_lr(it, args.warmup_iters, args.max_iters, args.max_lr, args.min_lr)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = get_batch(train_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            losses = estimate_loss(
                model, train_data, val_data, args.block_size, args.batch_size, args.eval_batches, device
            )
            elapsed = time.time() - t0
            print(
                f"iter {it:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f} "
                f"| lr {lr:.2e} | {elapsed:.1f}s"
            )
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": config,
                    "tokenizer_path": tokenizer_path,
                    "iter": it,
                    "args": vars(args),
                },
                out_path,
            )

    print(f"done. checkpoint saved to {out_path}")


if __name__ == "__main__":
    main()
