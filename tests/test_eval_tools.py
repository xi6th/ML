"""Tests for eval_tools.py: matching, scoring, summaries, and that the hand-written cases fit Daymark's real tools."""
import json

import pytest

import eval_tools as ev
import tool_calling as tc

SPEC = json.loads(ev.DEFAULT_CASES.read_text("utf-8"))
CASES = SPEC["cases"]


def call_text(name, args):
    return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_every_case_fits_daymarks_real_tools(case):
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in tc.agent_tool_defs(case["agent"])}
    assert case["agent"] in tc.load_agents() and case["user"].strip()
    if case["tool"] is None:
        assert "args" not in case
        return
    acceptable = case["tool"] if isinstance(case["tool"], list) else [case["tool"]]
    assert all(t in tools for t in acceptable), f"{acceptable} not offered to {case['agent']}"
    if len(acceptable) == 1:
        props = tools[acceptable[0]].get("properties", {})
        assert all(k in props for k in case["args"]), f"unknown argument in {case['args']}"
    if case.get("followup"):
        assert case["result"] and json.loads(case["result"]) is not None


def test_the_case_set_is_balanced():
    agents = {c["agent"] for c in CASES}
    assert agents == {"wins", "wellness", "notes", "tasks", "calendar", "meals"}
    assert 4 <= sum(1 for c in CASES if c["tool"] is None) <= 8 and len(CASES) >= 40
    assert len({c["id"] for c in CASES}) == len(CASES)


def test_matchers():
    assert ev.matches("High", "High") and not ev.matches("High", "high")
    assert ev.matches({"contains": "Visa"}, "my visa interview") and not ev.matches({"contains": "x"}, 5)
    assert ev.matches({"in": ["a", "b"]}, "b") and ev.matches({"len": 3}, [1, 2, 3]) and not ev.matches({"len": 3}, "abc")
    assert ev.matches(8, 8.0) and not ev.matches(8, True) and not ev.matches(7.5, 7)
    items = [{"date": "2026-11-28", "meal": "Dinner", "text": "Jollof rice"}]
    assert ev.matches({"any_item": {"meal": "Dinner", "text": {"contains": "jollof"}}}, items)
    assert not ev.matches({"any_item": {"meal": "Lunch"}}, items) and ev.matches({"any_item": {"text": ""}}, [{"text": ""}])


def case(id_):
    return next(c for c in CASES if c["id"] == id_)


def test_a_correct_call_scores_everything():
    r = ev.score_case(case("well-1"), call_text("wellness__log_checkin", {"energy": "High", "sleep_hours": 8, "water_glasses": 6}))
    assert (r["call"], r["tool"], r["valid"], r["args"], r["all"]) == (True, True, True, True, True)


@pytest.mark.parametrize("text,failing", [
    ("I logged it for you.", "call"),
    (call_text("wins__list_wins", {}), "tool"),
    (call_text("wellness__log_checkin", {"energy": "Great", "sleep_hours": 8, "water_glasses": 6}), "valid"),
    (call_text("wellness__log_checkin", {"energy": "High", "sleep_hours": 5, "water_glasses": 6}), "args"),
    (call_text("wellness__no_such_tool", {}), "tool"),
])
def test_each_kind_of_mistake_is_caught_where_it_happens(text, failing):
    r = ev.score_case(case("well-1"), text)
    assert not r[failing] and not r["all"]


def test_a_valid_call_to_the_wrong_tool_is_not_a_success():
    r = ev.score_case(case("wins-3"), call_text("wins__log_win", {"text": "x"}))
    assert r["valid"] and not r["tool"] and not r["all"]


def test_no_tool_cases_want_text():
    assert ev.score_case(case("none-1"), "Hello! How can I help?")["no_tool"]
    assert not ev.score_case(case("none-1"), call_text("wins__list_wins", {}))["no_tool"]


def test_any_of_several_tools_is_accepted():
    assert ev.score_case(case("well-3"), call_text("wellness__list_checkins", {}))["tool"]
    assert ev.score_case(case("well-3"), call_text("wellness__wellness_summary", {"days": 7}))["tool"]


def test_the_followup_wants_an_answer_not_another_call():
    assert ev.score_followup("Done: I logged your win.") and not ev.score_followup("ok")
    assert not ev.score_followup(call_text("wins__list_wins", {})) and not ev.score_followup("Sure <tool_call> maybe")


def test_evaluate_runs_each_case_feeds_the_result_back_and_summarises():
    seen = []

    def generate(messages, tools):
        seen.append(messages)
        last = messages[-1]
        if last["role"] == "tool":
            return "I added it to your wins."
        user = last["content"]
        if "statistics" in user:
            return call_text("wins__log_win", {"text": "I finished my statistics assignment"})
        return "Hello!" if user == "Hi!" else "I can't do that."

    picked = [case("wins-1"), case("none-1"), case("wins-2")]
    results = ev.evaluate(picked, SPEC["today"], generate)
    by = {r["id"]: r for r in results}
    assert by["wins-1"]["all"] and by["wins-1"]["followup"] is True and by["none-1"]["no_tool"] and not by["wins-2"]["call"]
    follow = seen[1]
    assert follow[-2]["tool_calls"][0]["function"]["arguments"] == {"text": "I finished my statistics assignment"} and follow[-1] == {"role": "tool", "content": case("wins-1")["result"]}
    assert seen[0][0]["content"] == tc.build_system("wins", "2026-11-27")
    s = ev.summarize(results)
    assert (s["cases"], s["tool_cases"], s["no_tool_cases"], s["call"], s["all"], s["no_tool"], s["followup"]) == (3, 2, 1, 50.0, 50.0, 100.0, 100.0)
    assert s["by_agent"]["wins"] == {"cases": 3, "all": 66.7}


def test_a_rerun_reuses_earlier_results():
    calls = []
    first = ev.evaluate([case("none-1")], SPEC["today"], lambda m, t: calls.append(1) or "Hi")
    again = ev.evaluate([case("none-1"), case("none-2")], SPEC["today"], lambda m, t: calls.append(1) or "Hi", done={"none-1": first[0]})
    assert len(calls) == 2 and again[0] is first[0]


def test_the_table_lists_each_variant():
    s = ev.summarize([{"id": "a", "agent": "wins", "call": True, "tool": True, "valid": True, "args": True, "all": True, "seconds": 2.0}])
    table = ev.format_table({"base": s, "tools": s})
    assert "base" in table and "tools" in table and "100.0%" in table


def test_device_selection_never_silently_falls_back():
    assert ev.resolve_device("auto", True) == "cuda" and ev.resolve_device("auto", False) == "cpu"
    assert ev.resolve_device("cpu", True) == "cpu" and ev.resolve_device("cuda", True) == "cuda"
    with pytest.raises(SystemExit):
        ev.resolve_device("cuda", False)
