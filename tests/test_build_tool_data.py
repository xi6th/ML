"""Tests for build_tool_data.py: valid gold calls, held-out phrasing, no leakage from the evaluation set, determinism."""
import json
import random
from collections import defaultdict
from datetime import date

import pytest

import build_tool_data as bd
import eval_tools as ev
import tool_calling as tc

TRAIN, VAL = bd.build(7, bd.DEFAULT_COUNTS, 40, 24)
ALL = TRAIN + VAL


def user_of(ex):
    return next(m["content"] for m in ex.messages if m["role"] == "user")


def test_the_build_is_deterministic_and_the_seed_matters():
    again = bd.build(7, bd.DEFAULT_COUNTS, 40, 24)
    assert [e.messages for e in again[0]] == [e.messages for e in TRAIN]
    other = bd.build(8, bd.DEFAULT_COUNTS, 40, 24)
    assert [e.messages for e in other[0]] != [e.messages for e in TRAIN]


def test_the_set_has_the_expected_shape():
    kinds = defaultdict(int)
    for e in TRAIN:
        kinds[e.kind] += 1
    assert kinds["call"] >= 240 and kinds["none"] >= 30 and kinds["qa"] >= 15
    assert 25 <= len(VAL) <= 60
    per_agent = defaultdict(int)
    for e in TRAIN:
        if e.kind == "call":
            per_agent[e.agent] += 1
    assert dict(per_agent) == bd.DEFAULT_COUNTS


def test_every_gold_call_is_offered_to_its_agent_and_passes_the_real_schema():
    assert [p for e in ALL for p in bd.problems(e)] == []
    calls = [c["function"]["name"] for e in ALL for m in e.messages for c in m.get("tool_calls", [])]
    assert len(set(calls)) >= 18  # the data touches most of the scoped tools, not just a few


def test_conversations_have_the_shape_the_model_will_see():
    for e in ALL:
        roles = [m["role"] for m in e.messages]
        assert roles == (["system", "user", "assistant", "tool", "assistant"] if e.kind == "call" else ["system", "user", "assistant"])
        assert e.messages[0]["content"] == tc.build_system(e.agent, e.today)
        if e.kind == "call":
            assert e.messages[2]["tool_calls"] and not e.messages[2]["content"] and e.messages[4]["content"].strip()
            assert json.loads(e.messages[3]["content"]) is not None


def test_no_evaluation_request_or_topic_leaks_into_training():
    eval_users = {c["user"].strip().lower().rstrip(".!?") for c in json.loads(ev.DEFAULT_CASES.read_text("utf-8"))["cases"]}
    users = [user_of(e).strip().lower().rstrip(".!?") for e in ALL]
    assert not eval_users & set(users)
    text = "\n".join(users + [json.dumps([c for m in e.messages for c in m.get("tool_calls", [])]).lower() for e in ALL])
    assert [w for w in bd.BANNED if w in text.lower()] == []


def test_validation_uses_phrasing_templates_that_training_never_saw():
    seen = {"train": defaultdict(set), "val": defaultdict(set)}
    for split, rows in (("train", TRAIN), ("val", VAL)):
        for e in rows:
            if "#" in e.template:
                family, idx = e.template.rsplit("#", 1)
                seen[split][family].add(int(idx))
    checked = 0
    for family, val_idx in seen["val"].items():
        train_idx = seen["train"].get(family, set())
        if max(val_idx | train_idx) >= 3:  # a family with 4+ templates holds the 4th out
            assert not val_idx & train_idx, family
            assert all(i % 4 == 3 for i in val_idx) and all(i % 4 != 3 for i in train_idx), family
            checked += 1
    assert checked >= 15


def test_requests_are_varied_not_repeated():
    users = [user_of(e) for e in TRAIN if e.kind == "call"]
    assert len(set(users)) / len(users) > 0.95


@pytest.mark.parametrize("seed", range(6))
def test_date_phrases_mean_the_dates_they_give(seed):
    rng = random.Random(seed)
    dt = bd.Dates(date(2026, 11, 27))  # a Friday
    for _ in range(300):
        w, d = dt.phrase(rng)
        assert d > dt.today
        if w == "tomorrow":
            assert (d - dt.today).days == 1
        elif w.startswith("in "):
            assert (d - dt.today).days == int(w.split()[1])
        elif w.startswith(("on ", "next ")):
            assert bd.WEEKDAYS[d.weekday()] == w.split()[-1] and (d - dt.today).days <= 7
        else:
            parts = w.split()
            month, day = (parts[0], int(parts[1])) if parts[0] in bd.MONTHS else (parts[1], int(parts[0]))
            assert bd.MONTHS[d.month - 1] == month and d.day == day
    for _ in range(50):
        w, d = dt.past(rng)
        assert d < dt.today


def test_phrase_helpers():
    assert bd.fill("Add {a} to {b}", a="x", b="y") == "Add x to y"
    assert [bd.at(w) for w in ["tomorrow", "on Friday", "next Monday", "in 3 days", "March 3"]] == ["tomorrow", "on Friday", "next Monday", "in 3 days", "on March 3"]
    assert bd.bare("on Friday") == "Friday" and bd.bare("March 3") == "March 3"


def test_answers_after_a_list_name_what_the_result_contained():
    for e in ALL:
        if e.kind == "call" and e.messages[2]["tool_calls"][0]["function"]["name"] == "wins__list_wins":
            result = json.loads(e.messages[3]["content"])
            answer = e.messages[4]["content"]
            assert all(item["text"] in answer for item in result) and (result or "haven't logged" in answer)


def test_every_example_renders_through_the_real_chat_template():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("tokenizer not cached")
    for e in random.Random(1).sample(ALL, 40):
        text = tok.apply_chat_template(e.messages, tools=tc.compact_tools(tc.agent_tool_defs(e.agent)), tokenize=False)
        assert ("<tool_call>" in text.split("<|im_start|>user", 1)[1]) == (e.kind == "call") and "<tools>" in text
