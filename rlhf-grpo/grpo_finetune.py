"""RL fine-tuning of the wiki GPT on "capital of <country>" prompts, using a
GRPO-style (group-relative policy optimization) objective: no learned reward
model (we have no human preference data to train one on — see conversation
context), instead a rule-based verifier reward grounded in
rlhf/capital_facts.json (itself mined + manually spot-checked from the
Wikipedia index). This is the same family as PPO but without the
multi-epoch importance-sampling ratio/clipping machinery: every batch is
on-policy (rollout then a single gradient step), so the PPO ratio is always
1 and clipping would be a no-op. A KL penalty against a frozen copy of the
starting checkpoint keeps the policy from drifting into reward hacking or
degenerate text.

Usage:
    python rlhf/grpo_finetune.py --steps 300
"""
import argparse
import copy
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "transformer-from-scratch"))
from model import GPT, GPTConfig  # noqa: E402
from tokenizer import decode, load_tokenizer  # noqa: E402

PROMPT_TEMPLATE = "The capital city of {country} is"
HELD_OUT_FRACTION = 0.2


def load_dataset(path: str, seed: int):
    data = json.loads(Path(path).read_text())
    rng = random.Random(seed)
    rng.shuffle(data)
    n_held = max(1, int(len(data) * HELD_OUT_FRACTION))
    return data[n_held:], data[:n_held]  # train, held_out


def truncate_at_period(text: str) -> str:
    idx = text.find(".")
    return text[: idx + 1] if idx != -1 else text


def reward_fn(generated_text: str, capital: str) -> float:
    """Rewards stating the answer first, then stopping — not just mentioning
    it somewhere in a long ramble. Two prior versions of this reward each
    fixed one failure mode and exposed another: rewarding substring-presence
    anywhere let the policy hedge by spamming several plausible capital
    names in a row ("Oslo Stockholm Oslo Oslo airport..."); adding a
    word-diversity penalty for that stopped the spam but pushed it toward
    unrelated gibberish after the answer instead ("Paris International
    Racewayrafts menstruates..."), since random unrelated words trivially
    maximize uniqueness. The model has no learned end-of-answer behavior, so
    this version grades and rewards only the text up to the first period —
    everything after a "." is free-form filler that isn't judged. Whether it
    is *correct* is still evaluated on the full untruncated text, so it
    can't dodge a wrong answer by burying "Paris" after a period."""
    text = generated_text.strip()
    text_lower = text.lower()
    capital_lower = capital.lower()
    answer_span = truncate_at_period(text_lower)

    if answer_span.startswith(capital_lower):
        base = 1.0
    elif capital_lower in text_lower:
        base = -0.3  # mentioned, but hedged/buried rather than answered cleanly
    else:
        base = -1.0

    if "." in text and base > 0:
        base += 0.2  # small bonus for learning to terminate the answer at all

    return base


def sequence_logprobs(model, full_idx: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Teacher-forced pass returning per-token log-prob of each actually
    generated token (positions >= prompt_len), shape (B, num_generated)."""
    logits, _ = model(full_idx[:, :-1])
    logprobs = F.log_softmax(logits, dim=-1)
    targets = full_idx[:, 1:]
    token_logprobs = logprobs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return token_logprobs[:, prompt_len - 1:]


def rollout_group(model, prompt_ids, group_size, max_new_tokens, temperature, top_k, device):
    idx = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return out


def run_eval(model, tok, examples, max_new_tokens, top_k, device, label):
    model.train(False)
    correct = 0
    for ex in examples:
        prompt_ids = tok.encode(PROMPT_TEMPLATE.format(country=ex["country"])).ids
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.7, top_k=top_k)
        text = decode(out[0, len(prompt_ids):].tolist(), tok)
        if reward_fn(text, ex["capital"]) > 0:
            correct += 1
    model.train(True)
    acc = correct / len(examples)
    print(f"[{label}] accuracy: {correct}/{len(examples)} ({acc:.0%})")
    return acc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/wiki_model_B.pt")
    parser.add_argument("--dataset", default="rlhf/capital_facts.json")
    parser.add_argument("--out", default="checkpoints/wiki_model_B_grpo.pt")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--countries-per-step", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config: GPTConfig = checkpoint["config"]
    tok = load_tokenizer(checkpoint["tokenizer_path"])

    policy = GPT(config).to(device)
    policy.load_state_dict(checkpoint["model_state"])

    reference = copy.deepcopy(policy)
    reference.train(False)
    for p in reference.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr)

    train_set, held_out = load_dataset(args.dataset, args.seed)
    print(f"train: {len(train_set)} countries, held-out: {len(held_out)} countries")

    print("--- before fine-tuning ---")
    run_eval(policy, tok, train_set, args.max_new_tokens, args.top_k, device, "train")
    best_held_out_acc = run_eval(policy, tok, held_out, args.max_new_tokens, args.top_k, device, "held-out")
    best_state = copy.deepcopy(policy.state_dict())
    best_step = 0

    running_reward = 0.0
    for step in range(1, args.steps + 1):
        batch = random.sample(train_set, min(args.countries_per_step, len(train_set)))
        optimizer.zero_grad()
        step_reward = 0.0
        n_rollouts = 0

        for ex in batch:
            prompt_ids = tok.encode(PROMPT_TEMPLATE.format(country=ex["country"])).ids
            prompt_len = len(prompt_ids)
            out = rollout_group(
                policy, prompt_ids, args.group_size, args.max_new_tokens,
                args.temperature, args.top_k, device,
            )
            rewards = torch.tensor(
                [reward_fn(decode(row[prompt_len:].tolist(), tok), ex["capital"]) for row in out],
                dtype=torch.float32, device=device,
            )
            step_reward += rewards.sum().item()
            n_rollouts += len(rewards)

            advantages = rewards - rewards.mean()
            if rewards.std() > 1e-6:
                advantages = advantages / (rewards.std() + 1e-6)

            policy_logprobs = sequence_logprobs(policy, out, prompt_len)
            with torch.no_grad():
                ref_logprobs = sequence_logprobs(reference, out, prompt_len)
            kl = policy_logprobs - ref_logprobs

            pg_loss = -(advantages.unsqueeze(1) * policy_logprobs).sum(dim=1).mean()
            kl_loss = kl.sum(dim=1).mean()
            loss = pg_loss + args.kl_coef * kl_loss
            (loss / len(batch)).backward()

        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        optimizer.step()

        avg_reward = step_reward / n_rollouts
        running_reward = 0.9 * running_reward + 0.1 * avg_reward if step > 1 else avg_reward
        if step % 10 == 0 or step == 1:
            print(f"step {step:4d} | avg reward {avg_reward:+.2f} | running {running_reward:+.2f}")

        if step % args.eval_interval == 0:
            print(f"--- eval at step {step} ---")
            run_eval(policy, tok, train_set, args.max_new_tokens, args.top_k, device, "train")
            held_out_acc = run_eval(policy, tok, held_out, args.max_new_tokens, args.top_k, device, "held-out")
            if held_out_acc > best_held_out_acc:
                best_held_out_acc = held_out_acc
                best_state = copy.deepcopy(policy.state_dict())
                best_step = step
                print(f"  new best held-out accuracy ({best_held_out_acc:.0%}) — checkpointed")

    print("--- after fine-tuning (final step, for reference) ---")
    run_eval(policy, tok, train_set, args.max_new_tokens, args.top_k, device, "train")
    run_eval(policy, tok, held_out, args.max_new_tokens, args.top_k, device, "held-out")

    print(f"\nsaving BEST checkpoint by held-out accuracy: step {best_step} ({best_held_out_acc:.0%}), "
          f"not the final step (early stopping — see grpo_train.log for why)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config,
            "tokenizer_path": checkpoint["tokenizer_path"],
            "model_state": best_state,
            "grpo_base_checkpoint": args.checkpoint,
            "grpo_best_step": best_step,
            "grpo_best_held_out_acc": best_held_out_acc,
        },
        args.out,
    )
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
