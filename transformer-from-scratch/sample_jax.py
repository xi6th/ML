"""Generates text from a trained checkpoint produced by train_jax.py.

Uses a fixed-shape, jit-compiled generation step (the sequence buffer is
always block_size long; a position pointer tracks how much is filled) so the
whole loop compiles once instead of once per growing sequence length.

Usage:
    python sample_jax.py --prompt "The scientist" --max-new-tokens 100
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
from flax import serialization

from model_jax import GPT, GPTConfig
from tokenizer import decode, load_tokenizer


def make_generate_step(model, top_k: int | None):
    def step(params, tokens, pos, rng, temperature):
        logits = model.apply(params, tokens, deterministic=True)
        logits_last = jax.lax.dynamic_slice_in_dim(logits, pos - 1, 1, axis=1)[:, 0, :]
        logits_last = logits_last / jnp.maximum(temperature, 1e-6)
        if top_k is not None:
            k = min(top_k, logits_last.shape[-1])
            top_vals, _ = jax.lax.top_k(logits_last, k)
            threshold = top_vals[:, -1:]
            logits_last = jnp.where(logits_last < threshold, -jnp.inf, logits_last)
        next_id = jax.random.categorical(rng, logits_last, axis=-1)
        tokens = jax.lax.dynamic_update_slice_in_dim(tokens, next_id[:, None], pos, axis=1)
        return tokens

    return jax.jit(step)


def generate(model, params, prompt_ids, max_new_tokens, block_size, temperature, top_k, rng):
    prompt_len = len(prompt_ids)
    total_len = min(prompt_len + max_new_tokens, block_size)
    if prompt_len + max_new_tokens > block_size:
        print(
            f"note: prompt ({prompt_len} chars) + max-new-tokens ({max_new_tokens}) exceeds "
            f"block_size ({block_size}); generation truncated to {total_len - prompt_len} new tokens"
        )

    tokens = jnp.zeros((1, block_size), dtype=jnp.int32)
    tokens = tokens.at[0, :prompt_len].set(jnp.array(prompt_ids, dtype=jnp.int32))

    step = make_generate_step(model, top_k)

    pos = prompt_len
    for _ in range(total_len - prompt_len):
        rng, sub = jax.random.split(rng)
        tokens = step(params, tokens, jnp.array(pos), sub, jnp.float32(temperature))
        pos += 1

    return tokens[0, :pos].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/model_jax.msgpack")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    meta = json.loads(checkpoint_path.with_suffix(".json").read_text())
    config = GPTConfig(**meta["config"])
    tok = load_tokenizer(meta["tokenizer_path"])

    model = GPT(config)
    dummy = jnp.zeros((1, config.block_size), dtype=jnp.int32)
    target_params = model.init(jax.random.PRNGKey(0), dummy, deterministic=True)
    params = serialization.from_bytes(target_params, checkpoint_path.read_bytes())

    rng = jax.random.PRNGKey(args.seed)
    prompt_ids = tok.encode(args.prompt).ids

    out_ids = generate(
        model, params, prompt_ids, args.max_new_tokens, config.block_size, args.temperature, args.top_k, rng
    )
    print(decode(out_ids, tok))


if __name__ == "__main__":
    main()
