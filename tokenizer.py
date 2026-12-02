"""Shared byte-level BPE tokenizer used by both the PyTorch and JAX training scripts.

Trains (or loads) a GPT-2-style ByteLevelBPETokenizer with a single
<|endoftext|> special token used as a document separator. Subword tokens let
the model's fixed block_size cover far more actual text than character-level
tokens did, which matters once the corpus is real prose rather than a few
templated sentences.
"""
from pathlib import Path
from typing import Iterable

import numpy as np
from tokenizers import ByteLevelBPETokenizer, Tokenizer

EOT_TOKEN = "<|endoftext|>"


def train_tokenizer(
    texts: Iterable[str],
    vocab_size: int,
    save_path: str,
    min_frequency: int = 2,
) -> Tokenizer:
    """Trains a byte-level BPE tokenizer on an iterable of text and saves it to save_path."""
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train_from_iterator(
        texts,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[EOT_TOKEN],
    )
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(out_path))
    return tokenizer


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def vocab_size(tokenizer: Tokenizer) -> int:
    return tokenizer.get_vocab_size()


def eot_id(tokenizer: Tokenizer) -> int:
    return tokenizer.token_to_id(EOT_TOKEN)


def dtype_for(tokenizer: Tokenizer) -> type:
    """The narrowest numpy int dtype that can hold any id in this tokenizer's vocab."""
    return np.uint16 if vocab_size(tokenizer) <= 65536 else np.uint32


def encode(text: str, tokenizer: Tokenizer) -> np.ndarray:
    return np.array(tokenizer.encode(text).ids, dtype=dtype_for(tokenizer))


def eot_array(tokenizer: Tokenizer) -> np.ndarray:
    """A length-1 array holding the <|endoftext|> id, dtype-matched for appending after encode()."""
    return np.array([eot_id(tokenizer)], dtype=dtype_for(tokenizer))


def decode(ids: Iterable[int], tokenizer: Tokenizer) -> str:
    return tokenizer.decode(list(ids))
