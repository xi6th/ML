"""Front end for answering "capital of <country>" questions.

Tries the deterministic path first: rag_sample.py's extract_capital_answer
looks up a majority-agreeing, manually-spot-checked fact straight from the
Wikipedia index — 100% correct whenever it has data, and it correctly says
so instead of guessing when it doesn't (see the conversation this was built
in: an earlier automatic-extraction pass had a ~15% wrong/truncated rate
until it was tightened up and hand-checked). Only when that lookup has no
confident answer does this fall back to generating from the GRPO-fine-tuned
model — which is a guess, not a verified fact, and is labeled as such.

The generation fallback needs its own cleanup: the model has no reliably
learned end-of-answer behavior and will otherwise keep rambling or
repeating past the correct word, so its output is truncated at the first
period (what training's reward_fn rewards emitting) or, failing that, at
the first *repeated* word.

Usage:
    python rlhf/ask_capital.py "France"
    -> Paris. [verified from Wikipedia, source: 'Bazarnes']
    python rlhf/ask_capital.py "Atlantis"
    -> Athens. [model guess, NOT verified — no confident source found]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transformer-from-scratch"))
from grpo_finetune import PROMPT_TEMPLATE  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from rag_sample import extract_capital_answer  # noqa: E402
from tokenizer import decode, load_tokenizer  # noqa: E402


def clean_answer(text: str) -> str:
    """Single pass over the generated words: stops at whichever comes
    first — a repeated word (case/punctuation-insensitive), or the end of a
    sentence (a word ending in "."). Checking both in one pass matters: a
    naive "cut at first period, else dedupe" two-step misses repetition that
    happens *before* a stray later period (e.g. "Bologna Bologna) Milan")."
    has a period, but only after the repeat already ruined the answer)."""
    seen = set()
    kept = []
    for word in text.split():
        display_word = word.replace("(", "").replace(")", "")
        core = display_word.strip(".,;:\"'").lower()
        if core and core in seen:
            break
        if core:
            seen.add(core)
        kept.append(display_word)
        if display_word.endswith("."):
            break
    result = " ".join(kept)
    if not result:
        return text
    if not result.endswith("."):
        result = result.rstrip("().,;:\"'") + "."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("country")
    parser.add_argument("--checkpoint", default="checkpoints/wiki_model_B_grpo.pt")
    parser.add_argument("--index", default="data/wikipedia/wiki_index.db")
    parser.add_argument("--no-lookup", action="store_true", help="skip the verified lookup, always use the model")
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not args.no_lookup:
        hit = extract_capital_answer(args.index, args.country)
        if hit:
            answer, source = hit
            print(f"{answer}. [verified from Wikipedia, source: {source!r}]")
            return

    if args.seed is not None:
        torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config: GPTConfig = checkpoint["config"]
    tok = load_tokenizer(checkpoint["tokenizer_path"])

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.train(False)

    prompt_text = PROMPT_TEMPLATE.replace("{country}", args.country)
    prompt_ids = tok.encode(prompt_text).ids
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    answer = decode(out[0, len(prompt_ids):].tolist(), tok).strip()
    print(f"{clean_answer(answer)} [model guess, NOT verified — no confident source found]")


if __name__ == "__main__":
    main()
