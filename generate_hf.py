"""Generates text from a base Hugging Face model, optionally with a LoRA
adapter fine-tuned by finetune_hf.py layered on top. Passing no --adapter
generates from the plain pretrained model, useful for comparing before/after.

Usage:
    python generate_hf.py --prompt "The scientist" --adapter checkpoints/hf_lora
    python generate_hf.py --prompt "The scientist" --model-name distilgpt2   # base model only
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default=None, help="Path to a LoRA adapter directory saved by finetune_hf.py")
    parser.add_argument("--model-name", default="distilgpt2", help="Base model (ignored if --adapter provides one)")
    parser.add_argument("--prompt", default="The scientist")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = args.model_name
    if args.adapter is not None:
        meta = json.loads((Path(args.adapter) / "finetune_meta.json").read_text())
        model_name = meta["base_model"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.train(False)

    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.temperature,
            top_k=args.top_k,
            pad_token_id=tokenizer.eos_token_id,
        )
    print(tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
