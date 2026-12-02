"""Tests for finetune_tools.py: the loss mask, the schedule, and a real (tiny-model) training run with save and resume."""
import argparse
import json
import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import finetune_tools as ft  # noqa: E402
import tool_calling as tc  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("Qwen2.5 tokenizer is not cached locally")


def example(user="Log a win: tidied the desk", call=None, answer="Logged it."):
    call = call or {"name": "wins__log_win", "arguments": {"text": "Tidied the desk"}}
    return {"agent": "wins", "today": "2026-11-27", "kind": "call", "messages": [
        {"role": "system", "content": tc.build_system("wins", "2026-11-27")}, {"role": "user", "content": user},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": call}]},
        {"role": "tool", "content": '{"ok": true}'}, {"role": "assistant", "content": answer}]}


def test_the_loss_covers_exactly_the_assistants_turns(tok):
    enc = ft.encode(tok, example(), 4000)
    ids, labels = enc["input_ids"], enc["labels"]
    target = tok.decode([t for t in labels if t != -100])
    assert target == '<tool_call>\n{"name": "wins__log_win", "arguments": {"text": "Tidied the desk"}}\n</tool_call><|im_end|>Logged it.<|im_end|>'
    assert all(l == -100 or l == i for l, i in zip(labels, ids))             # a label is the token itself or masked
    prompt_end = next(i for i, l in enumerate(labels) if l != -100)
    context = tok.decode(ids[:prompt_end])
    assert "Log a win: tidied the desk" in context and "<tools>" in context and context.endswith("<|im_start|>assistant\n")
    assert not enc["truncated"] and len(ids) == len(labels)


def test_a_plain_answer_has_one_target_turn_and_long_examples_are_cut(tok):
    ex = {"agent": "wins", "today": "2026-11-27", "kind": "none", "messages": [
        {"role": "system", "content": tc.build_system("wins", "2026-11-27")}, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi! How can I help?"}]}
    enc = ft.encode(tok, ex, 4000)
    assert tok.decode([t for t in enc["labels"] if t != -100]) == "Hi! How can I help?<|im_end|>"
    cut = ft.encode(tok, ex, 50)
    assert cut["truncated"] and len(cut["input_ids"]) == 50 == len(cut["labels"])


def test_spans_survive_text_that_looks_like_markers():
    text = "<|im_start|>user\nsay <|im_start|>assistant\n hi<|im_end|>\n<|im_start|>assistant\nok<|im_end|>\n"
    spans = ft.assistant_spans(text)
    assert [text[a:b] for a, b in spans][-1] == "ok<|im_end|>"


def test_the_schedule_warms_up_then_decays_to_a_tenth():
    lrs = [ft.lr_at(s, 40, 1e-3, 5) for s in range(1, 41)]
    assert lrs[0] == pytest.approx(2e-4) and lrs[4] == pytest.approx(1e-3) and lrs[-1] == pytest.approx(1e-4, rel=0.05)
    assert all(a >= b - 1e-12 for a, b in zip(lrs[4:], lrs[5:]))


# --------------------------------------------------------------------------- a real run on a tiny model


@pytest.fixture(scope="module")
def tiny(tok, tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    transformers.Qwen2ForCausalLM(cfg).save_pretrained(d / "model")
    tok.save_pretrained(d / "model")
    data = d / "data"
    data.mkdir()
    rows = [example(user=f"Log a win: item {i}", call={"name": "wins__log_win", "arguments": {"text": f"Item {i}"}}, answer=f"Logged item {i}.") for i in range(4)]
    for name in ("train.jsonl", "val.jsonl"):
        (data / name).write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    return d


def args_for(tiny, **over):
    base = dict(model=str(tiny / "model"), data_dir=str(tiny / "data"), out=str(tiny / "out"), best_out=str(tiny / "best"), epochs=1, max_steps=0,
                max_examples=0, grad_accum=2, lr=1e-2, warmup=1, rank=16, alpha=32, max_length=3400, eval_every=5, val_limit=4, max_minutes=0,
                threads=2, seed=1, resume=False)
    return argparse.Namespace(**(base | over))


def test_training_lowers_the_validation_loss_and_saves_a_servable_adapter(tiny, tok):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    base = AutoModelForCausalLM.from_pretrained(str(tiny / "model"), dtype=torch.float32)
    probe = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", target_modules=["q_proj", "v_proj"]))
    rows = [json.loads(line) for line in (tiny / "data" / "val.jsonl").read_text().splitlines()]
    before = ft.val_loss(probe, [ft.encode(tok, r, 3400) for r in rows])  # the untrained model's loss on the same examples

    result = ft.train(args_for(tiny, epochs=15, eval_every=5))
    meta = json.loads((tiny / "best" / "distill_meta.json").read_text())
    assert result["step"] == 30 and math.isfinite(meta["val_loss"]) and meta["val_loss"] < 0.9 * before
    assert meta["base_model"] == str(tiny / "model") and meta["step"] in (5, 10, 15, 20, 25, 30)
    for d in ("out", "best"):
        assert (tiny / d / "adapter_config.json").exists() and (tiny / d / "adapter_model.safetensors").exists()
    assert (tiny / "out" / "state.pt").exists()


def test_a_run_can_be_resumed_where_it_stopped(tiny, capsys):
    ft.train(args_for(tiny, out=str(tiny / "r_out"), best_out=str(tiny / "r_best"), max_steps=4, eval_every=2))
    state = torch.load(tiny / "r_out" / "state.pt", weights_only=False)
    assert state["step"] == 4
    ft.train(args_for(tiny, out=str(tiny / "r_out"), best_out=str(tiny / "r_best"), max_steps=6, eval_every=2, resume=True))
    printed = capsys.readouterr().out
    assert "resuming from step 4" in printed and "step    5/6" in printed and "step    1/6" not in printed
    assert torch.load(tiny / "r_out" / "state.pt", weights_only=False)["step"] == 6


def test_the_time_budget_stops_the_run_and_saves(tiny):
    result = ft.train(args_for(tiny, out=str(tiny / "b_out"), best_out=str(tiny / "b_best"), epochs=50, eval_every=100, max_minutes=1e-6))
    assert result["stopped_by_budget"] and result["step"] == 1 and (tiny / "b_out" / "adapter_model.safetensors").exists()
