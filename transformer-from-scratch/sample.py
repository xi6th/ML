"""Generates text from a trained checkpoint produced by train.py.

Usage:
    python sample.py --prompt "The scientist" --max-new-tokens 300
"""
import argparse

import torch

from model import GPT, GPTConfig
from tokenizer import decode, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--prompt", default="\n")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    config: GPTConfig = checkpoint["config"]
    tok = load_tokenizer(checkpoint["tokenizer_path"])

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.train(False)

    prompt_ids = tok.encode(args.prompt).ids
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        idx, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k
    )
    print(decode(out[0].tolist(), tok))


if __name__ == "__main__":
    main()
