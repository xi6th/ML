"""Tests for train_colab.py on a tiny random model (CPU). The GPU-only part, 4-bit loading, cannot run here."""
import argparse
import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")

import tool_calling as tc  # noqa: E402
import train_colab as tcol  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("Qwen2.5 tokenizer is not cached locally")


def example(i):
    return {"agent": "wins", "today": "2026-11-27", "kind": "call", "messages": [
        {"role": "system", "content": tc.build_system("wins", "2026-11-27")}, {"role": "user", "content": f"Log a win: item {i}"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "wins__log_win", "arguments": {"text": f"Item {i}"}}}]},
        {"role": "tool", "content": '{"ok": true}'}, {"role": "assistant", "content": f"Logged item {i}."}]}


@pytest.fixture(scope="module")
def tiny(tok, tmp_path_factory):
    d = tmp_path_factory.mktemp("colab")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(d / "model")
    tok.save_pretrained(d / "model")
    (d / "data").mkdir()
    rows = "\n".join(json.dumps(example(i)) for i in range(4))
    for name in ("train.jsonl", "val.jsonl"):
        (d / "data" / name).write_text(rows, "utf-8")
    return d


def args_for(tiny, **over):
    base = dict(model=str(tiny / "model"), data_dir=str(tiny / "data"), out=str(tiny / "out"), epochs=12, max_steps=0, max_examples=0, batch_size=1,
                grad_accum=2, lr=1e-2, rank=16, alpha=32, max_length=3400, eval_every=4, seed=1, four_bit=False)
    return argparse.Namespace(**(base | over))


def test_the_dataset_has_the_shape_the_trainer_needs():
    ds = tcol.EncodedDataset([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}])
    assert len(ds) == 1 and ds[0] == {"input_ids": [5, 6, 7], "labels": [-100, 6, 7], "attention_mask": [1, 1, 1]}


def test_four_bit_training_without_a_gpu_says_what_to_do(tiny):
    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    with pytest.raises(SystemExit) as e:
        tcol.train(args_for(tiny, four_bit=True))
    assert "GPU" in str(e.value) and "T4" in str(e.value)


def test_it_trains_lowers_the_loss_and_writes_an_adapter_the_api_can_serve(tiny, tok):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    import finetune_tools as ft

    probe = get_peft_model(AutoModelForCausalLM.from_pretrained(str(tiny / "model"), dtype=torch.float32), LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    rows = [json.loads(line) for line in (tiny / "data" / "val.jsonl").read_text().splitlines()]
    before = ft.val_loss(probe, [ft.encode(tok, r, 3400) for r in rows])

    meta = tcol.train(args_for(tiny))
    assert math.isfinite(meta["val_loss"]) and meta["val_loss"] < 0.9 * before
    out = tiny / "out"
    assert (out / "adapter_model.safetensors").exists() and (out / "adapter_config.json").exists()
    saved = json.loads((out / "distill_meta.json").read_text())   # api.py reads base_model from this file
    assert saved["base_model"] == str(tiny / "model") and saved["val_loss"] == meta["val_loss"] and saved["step"] >= 4


def test_the_saved_adapter_loads_back_onto_the_base_model(tiny, tok):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(str(tiny / "model"), dtype=torch.float32)
    model = PeftModel.from_pretrained(base, str(tiny / "out"))
    ids = torch.tensor([tok.encode("Log a win: item 0")])
    assert model(ids).logits.shape[-1] == len(tok)


def test_the_selective_loss_equals_the_standard_loss(tiny, tok):
    """The memory saving must not change the number: the same loss Hugging Face computes with full logits."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments

    import finetune_tools as ft

    base = AutoModelForCausalLM.from_pretrained(str(tiny / "model"), dtype=torch.float32)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    rows = [json.loads(line) for line in (tiny / "data" / "train.jsonl").read_text().splitlines()][:2]
    ds = tcol.EncodedDataset([ft.encode(tok, r, 3400) for r in rows])
    batch = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8)([ds[0]])
    trainer = tcol.selective_trainer_class()(model=model, args=TrainingArguments(output_dir=str(tiny / "x"), use_cpu=True, report_to="none"))
    model.train(False)
    with torch.no_grad():
        selective = trainer.compute_loss(model, dict(batch))
        standard = model(**batch).loss
    assert abs(selective.item() - standard.item()) < 1e-4, (selective.item(), standard.item())


def test_the_logged_training_loss_is_on_the_same_scale_as_the_validation_loss(tiny, tok):
    """With gradient accumulation the Trainer hands the loss the token count of the whole window and does not divide by the number of
    pieces. A loss that ignores it is reported (and back-propagated) accumulation-steps times too large: a run that showed a starting
    loss of 13 when the real figure was 1.6."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, DataCollatorForSeq2Seq, TrainingArguments

    import finetune_tools as ft

    base = AutoModelForCausalLM.from_pretrained(str(tiny / "model"), dtype=torch.float32)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    rows = [json.loads(line) for line in (tiny / "data" / "train.jsonl").read_text().splitlines()]
    ds = tcol.EncodedDataset([ft.encode(tok, r, 3400) for r in rows])
    args = TrainingArguments(output_dir=str(tiny / "scale"), use_cpu=True, report_to="none", per_device_train_batch_size=1, gradient_accumulation_steps=4,
                             learning_rate=1e-9, max_steps=2, logging_steps=1, save_strategy="no", eval_strategy="no", prediction_loss_only=True, seed=1)
    trainer = tcol.selective_trainer_class()(model=model, args=args, train_dataset=ds, eval_dataset=ds, processing_class=tok,
                                             data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8))
    trainer.train()  # the learning rate is ~0, so the model is unchanged and the logged loss is its loss on this data
    logged = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    evaluated = trainer.evaluate()["eval_loss"]
    assert logged and 0.75 < logged[0] / evaluated < 1.35, (logged, evaluated)
