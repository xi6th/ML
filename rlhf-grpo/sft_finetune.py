"""Supervised fine-tuning baseline, for comparison against grpo_finetune.py
on the same task and dataset: plain teacher-forced cross-entropy on
"The capital city of <country> is <capital>." examples, instead of RL with a
sparse ±1 reward. For a small, fixed, deterministic fact set like this one,
SFT gives a far denser gradient signal per example (every answer token is
supervised directly) than RL's one scalar reward per whole rollout, so it
should reach much higher training accuracy, faster. The open question this
comparison answers is whether that denser signal also generalizes better to
held-out countries, or just memorizes the training set harder.

Usage:
    python rlhf/sft_finetune.py --epochs 150
"""
import argparse
import copy
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transformer-from-scratch"))
from grpo_finetune import PROMPT_TEMPLATE, load_dataset, run_eval as check_accuracy  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402
from tokenizer import load_tokenizer  # noqa: E402


def build_examples(tok, dataset):
    examples = []
    for ex in dataset:
        prompt_text = PROMPT_TEMPLATE.replace("{country}", ex["country"])
        prompt_ids = tok.encode(prompt_text).ids
        full_text = prompt_text + " " + ex["capital"] + "."
        full_ids = tok.encode(full_text).ids
        examples.append((full_ids, len(prompt_ids)))
    return examples


def sft_loss(model, full_ids, prompt_len, device):
    idx = torch.tensor([full_ids], dtype=torch.long, device=device)
    logits, _ = model(idx[:, :-1])
    targets = idx[:, 1:].clone()
    targets[:, : prompt_len - 1] = -100  # don't supervise the prompt itself
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
    )
    return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/wiki_model_B.pt")
    parser.add_argument("--dataset", default="rlhf/capital_facts.json")
    parser.add_argument("--out", default="checkpoints/wiki_model_B_sft.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config: GPTConfig = checkpoint["config"]
    tok = load_tokenizer(checkpoint["tokenizer_path"])

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model_state"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_set, held_out = load_dataset(args.dataset, args.seed)
    train_examples = build_examples(tok, train_set)
    print(f"train: {len(train_set)} countries, held-out: {len(held_out)} countries")

    print("--- before fine-tuning ---")
    check_accuracy(model, tok, train_set, args.max_new_tokens, args.top_k, device, "train")
    best_held_out_acc = check_accuracy(model, tok, held_out, args.max_new_tokens, args.top_k, device, "held-out")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train(True)
        total_loss = 0.0
        for full_ids, prompt_len in train_examples:
            optimizer.zero_grad()
            loss = sft_loss(model, full_ids, prompt_len, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:4d} | avg loss {total_loss / len(train_examples):.3f}")

        if epoch % args.eval_interval == 0:
            print(f"--- eval at epoch {epoch} ---")
            check_accuracy(model, tok, train_set, args.max_new_tokens, args.top_k, device, "train")
            held_out_acc = check_accuracy(model, tok, held_out, args.max_new_tokens, args.top_k, device, "held-out")
            if held_out_acc > best_held_out_acc:
                best_held_out_acc = held_out_acc
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                print(f"  new best held-out accuracy ({best_held_out_acc:.0%}) — checkpointed")

    print("--- after fine-tuning (final epoch, for reference) ---")
    check_accuracy(model, tok, train_set, args.max_new_tokens, args.top_k, device, "train")
    check_accuracy(model, tok, held_out, args.max_new_tokens, args.top_k, device, "held-out")

    print(f"\nsaving BEST checkpoint by held-out accuracy: epoch {best_epoch} ({best_held_out_acc:.0%})")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config,
            "tokenizer_path": checkpoint["tokenizer_path"],
            "model_state": best_state,
            "sft_base_checkpoint": args.checkpoint,
            "sft_best_epoch": best_epoch,
            "sft_best_held_out_acc": best_held_out_acc,
        },
        args.out,
    )
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
