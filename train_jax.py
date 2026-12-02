"""Trains the GPT model defined in model_jax.py.

JAX/Flax/Optax counterpart to train.py — same architecture, same data, same
optimization schedule, so the two runs are directly comparable. See train.py's
docstring for the --train-bin/--val-bin/--tokenizer streaming path used for
large corpora (e.g. the Wikipedia dump prepared by data/prepare_wikipedia.py).

Usage:
    python train_jax.py --max-iters 3000
    python train_jax.py --corpus data/corpus.txt --out checkpoints/model_jax.msgpack
    python train_jax.py --train-bin data/wikipedia/train.bin --val-bin data/wikipedia/val.bin \\
        --tokenizer data/wikipedia/tokenizer.json --out checkpoints/wiki_model_jax.msgpack
"""
import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from model_jax import GPT, GPTConfig
from tokenizer import dtype_for, encode, load_tokenizer, train_tokenizer, vocab_size as tok_vocab_size


def get_batch(data: np.ndarray, block_size: int, batch_size: int, rng: np.random.Generator):
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[i:i + block_size] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + block_size + 1] for i in ix]).astype(np.int64)
    return jnp.array(x), jnp.array(y)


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
    data = encode(text, tok)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"corpus: {len(text):,} chars, {len(data):,} tokens, vocab size: {tok_vocab_size(tok)}")
    return train_data, val_data, args.tokenizer, tok_vocab_size(tok)


def make_train_step(model: GPT, optimizer: optax.GradientTransformation):
    def loss_fn(params, x, y, dropout_rng):
        logits = model.apply(params, x, deterministic=False, rngs={"dropout": dropout_rng})
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    def train_step(params, opt_state, x, y, dropout_rng):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, y, dropout_rng)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    return jax.jit(train_step)


def make_eval_step(model: GPT):
    def eval_step(params, x, y):
        logits = model.apply(params, x, deterministic=True)
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    return jax.jit(eval_step)


def estimate_loss(eval_step, params, train_data, val_data, block_size, batch_size, num_batches, rng):
    out = {}
    for name, data in [("train", train_data), ("val", val_data)]:
        losses = [float(eval_step(params, *get_batch(data, block_size, batch_size, rng))) for _ in range(num_batches)]
        out[name] = sum(losses) / len(losses)
    return out


def save_checkpoint(out_path: Path, params, config: GPTConfig, tokenizer_path: str):
    out_path.write_bytes(serialization.to_bytes(params))
    meta = {
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
        },
        "tokenizer_path": tokenizer_path,
    }
    out_path.with_suffix(".json").write_text(json.dumps(meta))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--train-bin", default=None, help="pre-tokenized train.bin from prepare_wikipedia.py")
    parser.add_argument("--val-bin", default=None, help="pre-tokenized val.bin from prepare_wikipedia.py")
    parser.add_argument("--tokenizer", default=None, help="tokenizer.json; required with --train-bin/--val-bin")
    parser.add_argument("--vocab-size", type=int, default=2000, help="BPE vocab size when auto-training a tokenizer from --corpus")
    parser.add_argument("--out", default="checkpoints/model_jax.msgpack")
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
    print(f"jax devices: {jax.devices()}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train_data, val_data, tokenizer_path, vsize = load_data(args, out_path)

    config = GPTConfig(
        vocab_size=vsize,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config)

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    dummy = jnp.zeros((1, args.block_size), dtype=jnp.int32)
    params = model.init(init_rng, dummy, deterministic=True)
    num_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
    print(f"model parameters: {num_params:,}")

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.min_lr,
        peak_value=args.max_lr,
        warmup_steps=args.warmup_iters,
        decay_steps=args.max_iters,
        end_value=args.min_lr,
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(schedule, weight_decay=args.weight_decay, b1=0.9, b2=0.95),
    )
    opt_state = optimizer.init(params)

    train_step = make_train_step(model, optimizer)
    eval_step = make_eval_step(model)
    np_rng = np.random.default_rng(args.seed)

    t0 = time.time()
    for it in range(args.max_iters):
        x, y = get_batch(train_data, args.block_size, args.batch_size, np_rng)
        rng, dropout_rng = jax.random.split(rng)
        params, opt_state, loss = train_step(params, opt_state, x, y, dropout_rng)

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            losses = estimate_loss(
                eval_step, params, train_data, val_data, args.block_size, args.batch_size, args.eval_batches, np_rng
            )
            elapsed = time.time() - t0
            print(
                f"iter {it:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f} "
                f"| lr {float(schedule(it)):.2e} | {elapsed:.1f}s"
            )
            save_checkpoint(out_path, params, config, tokenizer_path)

    print(f"done. checkpoint saved to {out_path}")


if __name__ == "__main__":
    main()
