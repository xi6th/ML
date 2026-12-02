"""The same small GPT-style decoder-only transformer as model.py, implemented in
JAX/Flax instead of PyTorch. Architecture is kept identical (causal self-attention,
pre-norm residual blocks, weight-tied output head) so the two implementations are
directly comparable.
"""
from dataclasses import dataclass

import jax.numpy as jnp
from flax import linen as nn


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, deterministic: bool):
        cfg = self.config
        B, T, C = x.shape
        head_dim = cfg.n_embd // cfg.n_head

        qkv = nn.Dense(3 * cfg.n_embd, name="qkv_proj")(x)
        q, k, v = jnp.split(qkv, 3, axis=-1)

        def split_heads(t):
            return t.reshape(B, T, cfg.n_head, head_dim).transpose(0, 2, 1, 3)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        att = jnp.einsum("bhtd,bhsd->bhts", q, k) / jnp.sqrt(head_dim)
        causal_mask = jnp.tril(jnp.ones((T, T), dtype=bool))
        att = jnp.where(causal_mask, att, -jnp.inf)
        att = nn.softmax(att, axis=-1)
        att = nn.Dropout(cfg.dropout)(att, deterministic=deterministic)

        y = jnp.einsum("bhts,bhsd->bhtd", att, v)
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C)
        y = nn.Dense(cfg.n_embd, name="out_proj")(y)
        y = nn.Dropout(cfg.dropout)(y, deterministic=deterministic)
        return y


class MLP(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, deterministic: bool):
        cfg = self.config
        x = nn.Dense(4 * cfg.n_embd)(x)
        x = nn.gelu(x)
        x = nn.Dense(cfg.n_embd)(x)
        x = nn.Dropout(cfg.dropout)(x, deterministic=deterministic)
        return x


class Block(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, x, deterministic: bool):
        x = x + CausalSelfAttention(self.config)(nn.LayerNorm()(x), deterministic)
        x = x + MLP(self.config)(nn.LayerNorm()(x), deterministic)
        return x


class GPT(nn.Module):
    config: GPTConfig

    @nn.compact
    def __call__(self, idx, deterministic: bool = True):
        cfg = self.config
        B, T = idx.shape

        tok_emb_layer = nn.Embed(cfg.vocab_size, cfg.n_embd, name="tok_emb")
        pos_emb = nn.Embed(cfg.block_size, cfg.n_embd, name="pos_emb")(jnp.arange(T))

        x = tok_emb_layer(idx) + pos_emb
        x = nn.Dropout(cfg.dropout)(x, deterministic=deterministic)

        for _ in range(cfg.n_layer):
            x = Block(cfg)(x, deterministic)

        x = nn.LayerNorm()(x)
        logits = tok_emb_layer.attend(x)  # weight tying: reuse token embedding as output head
        return logits
