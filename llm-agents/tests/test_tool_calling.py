"""Tests for tool_calling.py: Daymark's tool sets, compaction, parsing, streaming detection and validation."""
import json

import pytest

import tool_calling as tc

AGENTS = ["wins", "wellness", "notes", "tasks", "calendar", "meals"]


def names(agent):
    return [t["function"]["name"] for t in tc.agent_tool_defs(agent)]


def test_an_agents_tools_follow_daymarks_host_rules():
    wins = names("wins")
    assert "wins__log_win" in wins and "wins__list_wins" in wins          # its own feature: all tools
    assert "goals__list_goals" in wins and "tasks__list_tasks" in wins    # read features: reads only...
    assert "goals__create_goal" not in wins and "tasks__create_task" not in wins  # ...never their writes
    assert "memory__remember" in wins                                     # the shared memory is always there
    assert len(wins) == len(set(wins)) and all("__" in n for n in wins)
    assert not any(n.endswith("delete_task") for n in names("tasks"))     # destructive tools are never exported


@pytest.mark.parametrize("agent", AGENTS)
def test_every_scoped_agent_has_tools_and_a_compact_prompt(agent):
    assert names(agent)
    system = tc.build_system(agent, "2026-11-27")
    assert system.startswith(tc.SYSTEM_HEADER) and system.endswith("Today is 2026-11-27.") and len(system) < 1500


def test_compact_system_turns_daymarks_long_prompt_into_the_compact_one():
    role = tc.load_agents()["wins"]["Role"]
    daymark = f"You are one of the Daymark team...\n\nHOW YOU WORK...\n\nYour tools are named...\n\nYour role: {role}\n\nYou share a memory...\n\nHOW LONG...\n\nToday is 2026-11-27."
    assert tc.compact_system(daymark) == tc.build_system("wins", "2026-11-27")
    plain = "You are a helpful assistant. Answer briefly."
    assert tc.compact_system(plain) == plain  # not an agent prompt: left alone


def test_compaction_keeps_what_a_model_needs_and_drops_the_rest():
    full = tc.agent_tool_defs("tasks")
    by = {t["function"]["name"]: t for t in tc.compact_tools(full)}
    create = by["tasks__create_task"]["function"]
    props = create["parameters"]["properties"]
    assert create["description"].startswith("Create a work item") and len(create["description"]) <= 160  # long first sentence: cut with an ellipsis
    assert create["parameters"]["required"] == ["title"]
    assert props["priority"] == {"type": "string", "enum": ["Low", "Medium", "High", "Urgent"]}
    assert props["due"] == {"type": "string", "description": "YYYY-MM-DD"}
    assert props["goal"]["type"] == "string" and "anyOf" not in props["goal"]       # a reference: id or title
    assert props["title"] == {"type": "string"}                                      # lengths are dropped
    assert props["subtasks"]["items"]["type"] == "object" and "title" in props["subtasks"]["items"]["properties"]
    assert len(json.dumps(tc.compact_tools(full))) < 0.8 * len(json.dumps(full))
    assert full[0] is not by and tc.agent_tool_defs("tasks") == full                 # compaction does not change the originals


def test_parse_tool_calls_reads_what_qwen_writes():
    text = 'Sure.\n<tool_call>\n{"name": "wins__log_win", "arguments": {"text": "Shipped"}}\n</tool_call>'
    assert tc.parse_tool_calls(text) == ("Sure.", [{"name": "wins__log_win", "arguments": {"text": "Shipped"}}])
    two = '<tool_call>{"name": "a", "arguments": {}}</tool_call>\n<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'
    assert [c["name"] for c in tc.parse_tool_calls(two)[1]] == ["a", "b"]
    assert tc.parse_tool_calls('<tool_call>{"name": "a", "arguments": "{\\"x\\": 1}"}</tool_call>')[1][0]["arguments"] == {"x": 1}  # double-encoded
    assert tc.parse_tool_calls('<tool_call>{"name": "a", "arguments": {"x": 1,},}</tool_call>')[1][0]["arguments"] == {"x": 1}      # trailing commas


@pytest.mark.parametrize("text", ["plain answer", "<tool_call>not json</tool_call>", '<tool_call>{"arguments": {}}</tool_call>', '<tool_call>{"name": "a"', "<tool_call>[1]</tool_call>"])
def test_what_is_not_a_readable_call_stays_text(text):
    assert tc.parse_tool_calls(text) == (text.strip(), [])


def test_the_stream_filter_never_leaks_a_split_marker():
    f = tc.ToolCallFilter()
    shown = [f.feed(p) for p in ["Hi <", "tool", "_call>", '{"name": "a", "arguments": {}}', "</tool_call>"]]
    assert "".join(shown) == "Hi " and f.finish() == ("", [{"name": "a", "arguments": {}}])
    f = tc.ToolCallFilter()
    assert f.feed("a < b and <tool") == "a < b and "                    # "<tool" might still become the marker: held back
    assert f.feed(" nope") == "<tool nope" and f.finish() == ("", [])  # ...until the next piece shows it is not


def test_validate_args_uses_daymarks_real_schemas():
    schema = tc.full_schema_of("tasks", "tasks__create_task")
    assert tc.validate_args(schema, {"title": "Pay rent", "due": "2026-12-01", "priority": "High", "tags": ["home"]}) == []
    errors = " | ".join(tc.validate_args(schema, {"title": "", "due": "tomorrow", "priority": "Huge", "tags": "x"}))
    assert "too short" in errors and "does not match" in errors and "not one of" in errors and "must be a list" in errors
    assert tc.validate_args(schema, {}) == ["arguments: missing required 'title'"]
    assert tc.validate_args(tc.full_schema_of("wellness", "wellness__log_checkin"), {"energy": "High", "water_glasses": 2.5})  # not a whole number
    ref = tc.full_schema_of("tasks", "tasks__get_task")
    assert tc.validate_args(ref, {"task": 12}) == [] and tc.validate_args(ref, {"task": "Pay rent"}) == [] and tc.validate_args(ref, {"task": True})


def test_to_openai_calls_writes_arguments_as_a_json_string():
    call = tc.to_openai_calls([{"name": "a", "arguments": {"x": "é"}}], start=2)[0]
    assert call["index"] == 2 and call["type"] == "function" and call["function"] == {"name": "a", "arguments": '{"x": "é"}'}


# --------------------------------------------------------------------------- repairing a small model's slips


def create_task_schema():
    return tc.full_schema_of("tasks", "tasks__create_task")


def test_repair_fixes_the_slips_the_baseline_showed():
    bad = {"title": "Pay Electricity Bill", "description": "Make payment.", "type": "Task", "story": "", "as_a": "", "acceptance_criteria": [], "project": "",
           "due": "2026-12-05T00:00:00Z", "start_date": "", "priority": "medium", "status": "To do", "tags": [], "bogus": 1}
    assert tc.validate_args(create_task_schema(), bad)
    fixed = tc.repair_arguments(create_task_schema(), bad)
    assert tc.validate_args(create_task_schema(), fixed) == []
    assert fixed == {"title": "Pay Electricity Bill", "description": "Make payment.", "type": "Task", "due": "2026-12-05", "priority": "Medium", "status": "To do"}


def test_repair_converts_numbers_and_booleans_written_as_text():
    s = tc.full_schema_of("wellness", "wellness__log_checkin")
    fixed = tc.repair_arguments(s, {"energy": "high", "sleep_hours": "7.5", "water_glasses": "6", "movement_minutes": 40.0, "note": None})
    assert fixed == {"energy": "High", "sleep_hours": 7.5, "water_glasses": 6, "movement_minutes": 40} and tc.validate_args(s, fixed) == []
    assert isinstance(fixed["water_glasses"], int) and isinstance(fixed["movement_minutes"], int)
    assert tc.repair_arguments(tc.full_schema_of("tasks", "tasks__list_tasks"), {"include_subtasks": "true"}) == {"include_subtasks": True}


def test_repair_works_inside_lists_of_objects_and_keeps_a_required_empty_value():
    s = tc.full_schema_of("meals", "meals__set_meals")
    clear = {"meals": [{"date": "2026-12-01T09:00:00", "meal": "lunch", "text": ""}]}  # clearing a slot: text is required and empty on purpose
    assert tc.repair_arguments(s, clear) == {"meals": [{"date": "2026-12-01", "meal": "Lunch", "text": ""}]}
    sub = tc.full_schema_of("tasks", "tasks__add_subtasks")
    assert tc.repair_arguments(sub, {"task": "thesis", "subtasks": [{"title": "outline", "due": ""}, {"title": "draft"}]}) == {"task": "thesis", "subtasks": [{"title": "outline"}, {"title": "draft"}]}
    assert tc.repair_arguments(tc.full_schema_of("tasks", "tasks__create_task"), {"title": "x", "tags": "home"}) == {"title": "x", "tags": ["home"]}


def test_repair_never_invents_and_leaves_hopeless_values_to_be_reported():
    s = create_task_schema()
    assert tc.repair_arguments(s, {"title": "x", "priority": "Huge", "due": "tomorrow"}) == {"title": "x", "priority": "Huge", "due": "tomorrow"}
    assert tc.validate_args(s, tc.repair_arguments(s, {"title": "x", "priority": "Huge"}))  # still reported as invalid
    assert tc.repair_arguments(s, {"title": ""}) == {"title": ""}  # a required value is never dropped
    assert tc.repair_arguments(s, "not an object") == "not an object"


def test_repair_leaves_already_valid_arguments_exactly_as_they_were():
    import build_tool_data as bd

    train, val = bd.build(7, bd.DEFAULT_COUNTS, 40, 24)
    checked = 0
    for ex in train + val:
        for m in ex.messages:
            for call in m.get("tool_calls", []):
                fn = call["function"]
                schema = tc.full_schema_of(ex.agent, fn["name"])
                assert tc.repair_arguments(schema, fn["arguments"]) == fn["arguments"], (fn["name"], fn["arguments"])
                checked += 1
    assert checked >= 250


def test_repair_call_uses_the_matching_schema_only():
    schemas = {"wins__log_win": tc.full_schema_of("wins", "wins__log_win")}
    assert tc.repair_call({"name": "wins__log_win", "arguments": {"text": "x", "goal": ""}}, schemas)["arguments"] == {"text": "x"}
    unknown = {"name": "other__tool", "arguments": {"a": ""}}
    assert tc.repair_call(unknown, schemas) == unknown


def test_a_mangled_tool_name_resolves_to_the_one_tool_it_can_only_mean():
    sol = {"ask_tasks", "ask_web", "ask_notes", "memory__remember", "memory__list_memories"}
    for said, meant in [("web", "ask_web"), ("ask_web", "ask_web"), ("Ask_Web", "ask_web"), ("ask-web", "ask_web"), ("remember", "memory__remember"),
                        ("memory_remember", "memory__remember"), ("MEMORY__REMEMBER", "memory__remember")]:
        assert tc.resolve_tool_name(said, sol) == meant, said
    tasks = {t["function"]["name"] for t in tc.agent_tool_defs("tasks")}
    assert tc.resolve_tool_name("create_task", tasks) == "tasks__create_task" and tc.resolve_tool_name("tasks_set_task_status", tasks) == "tasks__set_task_status"


def test_a_name_that_could_mean_several_tools_or_none_is_never_guessed():
    tasks = {t["function"]["name"] for t in tc.agent_tool_defs("tasks")}
    assert tc.resolve_tool_name("task", tasks) is None        # ends several tools: tasks__get_task, ...
    assert tc.resolve_tool_name("list", tasks) is None
    assert tc.resolve_tool_name("move_task", tasks) is None   # no such tool: the model made it up
    assert tc.resolve_tool_name("", tasks) is None and tc.resolve_tool_name("ab", {"xab"}) is None  # too short to trust
    assert tc.resolve_tool_name("anything", set()) is None


def test_repair_call_renames_the_tool_and_repairs_the_arguments_against_it():
    offered = {t["function"]["name"]: t["function"]["parameters"] for t in tc.agent_tool_defs("wins")}
    fixed = tc.repair_call({"name": "log_win", "arguments": {"text": "Shipped", "goal": ""}}, offered)
    assert fixed == {"name": "wins__log_win", "arguments": {"text": "Shipped"}}
    ghost = {"name": "move_task", "arguments": {"a": ""}}
    assert tc.repair_call(ghost, offered) == ghost


def test_a_missing_or_shrunken_request_becomes_the_users_own_message():
    schemas = {"ask_tasks": {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}, "wins__list_wins": {"type": "object", "properties": {}}}
    user = "What's due today?"
    assert tc.fill_request({"name": "ask_tasks", "arguments": {}}, schemas, user)["arguments"] == {"request": user}
    assert tc.fill_request({"name": "ask_tasks", "arguments": {"request": "today"}}, schemas, user)["arguments"] == {"request": user}
    long = {"name": "ask_tasks", "arguments": {"request": "List the user's tasks that are due today, 2026-11-27, with their priorities."}}
    assert tc.fill_request(long, schemas, user) == long                                      # a fuller request the model wrote is kept
    other = {"name": "wins__list_wins", "arguments": {}}
    assert tc.fill_request(other, schemas, user) == other                                    # tools without a `request` are left alone
    assert tc.fill_request({"name": "ask_tasks", "arguments": {}}, schemas, "  ")["arguments"] == {}  # nothing to fill it with


ALL_ASK = {f"ask_{sid}" for sid in tc.ROUTES}


@pytest.mark.parametrize("text,specialist", [
    ("what lectures do I have today?", "courses"), ("do I have any classes tomorrow", "courses"), ("what's due today?", "tasks"),
    ("add a note called book list", "notes"), ("how did I sleep this week?", "wellness"), ("what's for dinner this week?", "meals"),
    ("what is the latest news on the UK graduate route", "web"), ("what do I need for a graduate route visa application", "visa"), ("log a win: finished my report", "wins"), ("quiz me on chapter 3", "quizzes"),
    ("make flashcards from my cloud notes", None), ("Lectures", "courses"), ("any LECTURE notes about sleep?", None),
])
def test_the_guides_safety_net_picks_the_one_clear_specialist(text, specialist):
    call = tc.route_fallback(text, ALL_ASK)
    assert (call["name"] if call else None) == (f"ask_{specialist}" if specialist else None), (text, call)
    if call:
        assert call["arguments"] == {"request": text}


@pytest.mark.parametrize("text", ["hi", "hello there", "thanks!", "what can you do?", "", "   ", "tell me a joke"])
def test_greetings_and_chatter_are_left_to_the_model(text):
    assert tc.route_fallback(text, ALL_ASK) is None


def test_the_safety_net_only_offers_specialists_that_exist_in_the_request():
    assert tc.route_fallback("what lectures do I have today?", {"ask_tasks", "ask_notes"}) is None
    assert tc.route_fallback("what lectures do I have today?", {"ask_courses"})["name"] == "ask_courses"
    assert tc.route_fallback("what lectures do I have today?", {"tasks__list_tasks"}) is None  # a specialist's own tools are not the guide's
    assert tc.route_fallback("lectures", set()) is None


def test_every_route_names_a_real_daymark_specialist():
    assert set(tc.ROUTES) <= {a for a in tc.load_agents()}
