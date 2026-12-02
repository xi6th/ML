"""Fine-tune a Qwen model to call Daymark's tools on a GPU (Google Colab's free T4, Kaggle...).

Same data, same prompt format and same loss mask as finetune_tools.py (it imports its encoder), but built for a GPU:

* the base model is loaded in 4 bits (QLoRA) so a 3-4B model fits in a T4's 15 GB;
* Hugging Face's Trainer does mixed precision (fp16 on a T4, bf16 where supported), gradient checkpointing, evaluation and the
  checkpoints, and keeps the best one by validation loss.

The result is a LoRA adapter folder that api.py serves (DISTILL_ADAPTER=...) and eval_tools.py evaluates, exactly like the one
finetune_tools.py writes. Run it from the folder that holds tool_calling.py, finetune_tools.py and data/daymark/ (colab_bundle.zip):

    python train_colab.py --model Qwen/Qwen2.5-3B-Instruct --epochs 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import finetune_tools as ft

ROOT = Path(__file__).resolve().parent


class EncodedDataset:
    """A list of {input_ids, labels, attention_mask}: the shape Trainer's collator wants."""

    def __init__(self, rows: list[dict]):
        self.rows = [{"input_ids": r["input_ids"], "labels": r["labels"], "attention_mask": [1] * len(r["input_ids"])} for r in rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        return self.rows[i]


def selective_trainer_class():
    """A Trainer whose loss runs the language-model head only at the positions that count (the assistant's turns). A full pass scores
    every position against a ~150,000-word vocabulary: for a 3,000-token example that is several GB of memory and about 15% of the
    compute. Skipping the rest is what lets a 7-8B model fit in a T4's 15 GB."""
    import torch.nn.functional as F
    from transformers import Trainer

    class SelectiveLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            causal = model.base_model.model if hasattr(model, "peft_config") else model  # the PEFT wrapper -> the causal LM inside
            hidden = causal.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
            targets = inputs["labels"][:, 1:]
            keep = targets != -100
            logits = causal.lm_head(hidden[:, :-1][keep]).float()
            if num_items_in_batch is not None:
                # Training with gradient accumulation: the Trainer passes the number of target tokens in the whole window and does NOT divide
                # by the number of pieces, so each piece contributes its sum over that count. A plain mean here would make the loss, and its
                # gradient, accumulation-steps times too large.
                loss = F.cross_entropy(logits, targets[keep], reduction="sum") / num_items_in_batch
            else:
                loss = F.cross_entropy(logits, targets[keep])  # evaluation: the mean over the example's target tokens
            return (loss, {"loss": loss}) if return_outputs else loss

    return SelectiveLossTrainer


def load_model(model_name: str, four_bit: bool, rank: int, alpha: int):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if four_bit:
        compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # a T4 has no bf16
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quant, device_map={"": 0})
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    cfg = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    return get_peft_model(model, cfg)


def train(args) -> dict:
    import torch
    from transformers import AutoTokenizer, DataCollatorForSeq2Seq, TrainingArguments

    cuda = torch.cuda.is_available()
    four_bit = cuda if args.four_bit is None else args.four_bit
    if four_bit and not cuda:
        raise SystemExit("4-bit training needs a GPU: in Colab choose Runtime > Change runtime type > T4 GPU (or pass --no-4bit on a CPU).")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    data = Path(args.data_dir)
    train_rows = ft.load_split(data / "train.jsonl", tokenizer, args.max_length)
    val_rows = ft.load_split(data / "val.jsonl", tokenizer, args.max_length)
    if args.max_examples:
        train_rows, val_rows = train_rows[: args.max_examples], val_rows[: max(args.max_examples // 4, 1)]
    print(f"model {args.model} | train {len(train_rows)} examples ({sum(len(r['input_ids']) for r in train_rows):,} tokens) | val {len(val_rows)} | "
          f"{'4-bit QLoRA on ' + torch.cuda.get_device_name(0) if four_bit else 'full precision'}", flush=True)

    model = load_model(args.model, four_bit, args.rank, args.alpha)
    model.print_trainable_parameters()
    bf16 = bool(cuda and torch.cuda.is_bf16_supported())
    out = Path(args.out)
    steps_per_epoch = max(len(train_rows) // (args.batch_size * args.grad_accum), 1)
    eval_every = args.eval_every or max(steps_per_epoch // 2, 1)
    targs = TrainingArguments(
        output_dir=str(out / "runs"), num_train_epochs=args.epochs, max_steps=args.max_steps or -1,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(steps_per_epoch // 4, 1), weight_decay=0.0,
        fp16=cuda and not bf16, bf16=bf16, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit" if four_bit else "adamw_torch", max_grad_norm=1.0,
        logging_steps=max(eval_every // 5, 1), eval_strategy="steps", eval_steps=eval_every, save_strategy="steps", save_steps=eval_every,
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", remove_unused_columns=False, seed=args.seed, use_cpu=not cuda, prediction_loss_only=True,
    )
    trainer = selective_trainer_class()(model=model, args=targs, train_dataset=EncodedDataset(train_rows), eval_dataset=EncodedDataset(val_rows),
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8), processing_class=tokenizer)
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(out))  # the best checkpoint (load_best_model_at_end): adapter_model.safetensors + adapter_config.json
    meta = {"base_model": args.model, "val_loss": metrics["eval_loss"], "step": trainer.state.global_step, "rank": args.rank, "lr": args.lr,
            "epochs": args.epochs, "data": "data/daymark (build_tool_data.py)", "trained_with": "train_colab.py (QLoRA)" if four_bit else "train_colab.py"}
    (out / "distill_meta.json").write_text(json.dumps(meta, indent=1), "utf-8")  # api.py reads the base model from here
    print(f"saved the best adapter to {out}: validation loss {metrics['eval_loss']:.4f}", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "daymark"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "tools_lora_colab"))
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps (default: the epochs)")
    ap.add_argument("--max-examples", type=int, default=0, help="use only the first N training examples (a quick check)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=3400)
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps between evaluations (default: twice an epoch)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--no-4bit", dest="four_bit", action="store_false", default=None, help="full-precision weights (a CPU, or a GPU big enough)")
    args = ap.parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
