"""Fine-tunes openai/whisper-base.en via LoRA on data/voice_samples.jsonl --
(audio, transcript) pairs of one specific user's own voice, collected by
collect_voice_data.py -- so speech recognition gets more accurate for that
person specifically.

Mirrors finetune_distill.py's conventions (manual training loop, no HF
Trainer; held-out validation split so train_loss/val_loss can be compared;
best-by-val-loss checkpoint saved separately from the latest one), adapted
for Whisper being an encoder-decoder model rather than a causal LM:

- LoRA targets q_proj/v_proj, which matches Whisper's attention layers in
  all three attention blocks per layer (encoder self-attn, decoder
  self-attn, decoder cross-attn) with no prefixing needed.
- task_type is left unset (neither CAUSAL_LM nor SEQ_2_SEQ_LM): PEFT's
  SEQ_2_SEQ_LM wrapper assumes a text-to-text forward signature
  (input_ids/decoder_input_ids), which doesn't match Whisper's audio-based
  one (input_features) and raises a duplicate-kwarg TypeError at the first
  training step. Leaving task_type unset gives a generic PeftModel that
  just passes through whatever kwargs the base model actually expects.
- The tokenizer prepends a <|startoftranscript|> token to every label
  sequence; it's stripped before the forward pass because Whisper's own
  forward() auto-shifts labels into decoder inputs using
  config.decoder_start_token_id and would otherwise duplicate it.
- WhisperFeatureExtractor always pads/truncates audio to a fixed 30s
  window, so batching needs no length bucketing on the audio side (only
  the label/text side varies in length).
- No gradient checkpointing: at this model size (~73M params) a full
  forward+backward step measures ~3.4s on this CPU, so the memory-saving
  recompute tradeoff needed for the much larger LLM fine-tune isn't
  warranted here.

Usage:
    python finetune_whisper.py --max-steps 300
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from scipy.io import wavfile
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def load_examples(path, processor):
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            sample_rate, audio_int16 = wavfile.read(item["audio"])
            if sample_rate != 16000:
                raise ValueError(f"{item['audio']}: expected 16000 Hz, got {sample_rate} Hz")
            audio = audio_int16.astype(np.float32) / 32768.0

            input_features = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
            input_features = np.asarray(input_features, dtype=np.float32)

            label_ids = processor.tokenizer(item["text"]).input_ids
            label_ids = label_ids[1:]  # drop the duplicate <|startoftranscript|>; forward() re-adds its own via decoder_start_token_id

            examples.append({"text": item["text"], "input_features": input_features, "labels": label_ids})
    return examples


def collate(batch):
    input_features = torch.tensor(np.stack([b["input_features"] for b in batch]), dtype=torch.float32)
    max_len = max(len(b["labels"]) for b in batch)
    labels = []
    for b in batch:
        ids = b["labels"]
        pad = max_len - len(ids)
        labels.append(ids + [-100] * pad)
    return input_features, torch.tensor(labels, dtype=torch.long)


def compute_val_loss(model, examples, batch_size, device):
    """Runs a no-grad pass over the held-out set, toggling train/inference
    mode around it so dropout etc. stay off only for this measurement."""
    model.train(False)
    total_loss, total_examples = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            chunk = examples[start:start + batch_size]
            input_features, labels = collate(chunk)
            input_features, labels = input_features.to(device), labels.to(device)
            loss = model(input_features=input_features, labels=labels).loss
            total_loss += loss.item() * len(chunk)
            total_examples += len(chunk)
    model.train(True)
    return total_loss / total_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-name", default="openai/whisper-base.en")
    parser.add_argument("--data", default="data/voice_samples.jsonl")
    parser.add_argument("--out", default="checkpoints/whisper_lora")
    parser.add_argument("--best-out", default="checkpoints/whisper_lora_best")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    processor = WhisperProcessor.from_pretrained(args.model_name)

    examples = load_examples(args.data, processor)
    print(f"loaded {len(examples)} voice samples from {args.data}")

    shuffled = list(examples)
    random.Random(args.seed).shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * args.val_fraction))
    val_examples = shuffled[:n_val]
    train_examples = shuffled[n_val:]
    print(f"split into {len(train_examples)} train / {len(val_examples)} held-out validation examples")

    model = WhisperForConditionalGeneration.from_pretrained(args.model_name, dtype=torch.float32).to(device)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    out_path = Path(args.out)
    out_path.mkdir(parents=True, exist_ok=True)
    best_out_path = Path(args.best_out)
    best_out_path.mkdir(parents=True, exist_ok=True)

    rng = torch.Generator().manual_seed(args.seed)

    meta = {
        "base_model": args.model_name,
        "held_out_texts": [e["text"] for e in val_examples],
    }

    effective_batch = args.batch_size * args.grad_accum_steps
    print(f"micro-batch {args.batch_size} x {args.grad_accum_steps} grad-accum steps = effective batch {effective_batch}")

    t0 = time.time()
    running_loss = 0.0
    best_val_loss = float("inf")
    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum_steps):
            idx = torch.randint(0, len(train_examples), (args.batch_size,), generator=rng)
            batch = [train_examples[i] for i in idx.tolist()]
            input_features, labels = collate(batch)
            input_features, labels = input_features.to(device), labels.to(device)

            loss = model(input_features=input_features, labels=labels).loss
            (loss / args.grad_accum_steps).backward()
            step_loss += loss.item() / args.grad_accum_steps
        optimizer.step()
        running_loss += step_loss

        if step % args.eval_interval == 0 or step == args.max_steps:
            avg_train_loss = running_loss / args.eval_interval
            running_loss = 0.0
            val_loss = compute_val_loss(model, val_examples, args.batch_size, device)
            elapsed = time.time() - t0
            print(f"step {step:5d} | train_loss {avg_train_loss:.4f} | val_loss {val_loss:.4f} | {elapsed:.1f}s")
            model.save_pretrained(out_path)
            processor.save_pretrained(out_path)
            (out_path / "whisper_meta.json").write_text(json.dumps(meta))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                model.save_pretrained(best_out_path)
                processor.save_pretrained(best_out_path)
                (best_out_path / "whisper_meta.json").write_text(json.dumps({**meta, "val_loss": best_val_loss, "step": step}))

    print(f"done. latest LoRA adapter saved to {out_path}, best-by-val-loss ({best_val_loss:.4f}) saved to {best_out_path}")


if __name__ == "__main__":
    main()
