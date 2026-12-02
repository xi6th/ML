"""Tests for the agent layer: tools, host permissions, the loop, the model client, MCP, routing and /agent."""
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import mcp
from agent.client import ChatClient
from agent.host import Toolbox
from agent.loop import LoopOptions, Stopped, lenient_parse, run_loop
from agent.runtime import Callbacks, run_agent
from agent.tool import Def, P, Server, ToolError, boolean, choice, integer, string
from agent.tools import Context, registry
from agent.types import ToolCall, TurnError, TurnResult


# --------------------------------------------------------------------------- helpers


def call(name, args="{}", id_="c1"):
    return ToolCall(id_, name, args if isinstance(args, str) else json.dumps(args))


class Script:
    """A fake model: returns the prepared turns in order and records what it was shown."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def __call__(self, messages, tools, on_delta):
        self.seen.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools]})
        t = self.turns.pop(0)
        if isinstance(t, Exception):
            raise t
        if on_delta and t.content and not t.tool_calls:
            on_delta(t.content)
        return t


def say(text):
    return TurnResult(200, text)


def use(*calls, text=""):
    return TurnResult(200, text, list(calls))


def echo_server(counter=None):
    def run(a):
        if counter is not None:
            counter.append(a.str("q"))
        return {"echo": a.str("q")}

    return Server("t", "test", (
        Def("echo", "Echo", run, input=(P("q", string().at_least(1)),)),
        Def("save", "Save", lambda a: "saved", write=True),
        Def("wipe", "Wipe", lambda a: "wiped", write=True, destructive=True),
        Def("boom", "Boom", lambda a: 1 / 0),
    ))


def host_for(server, **kw):
    return Toolbox({"t": server}).tools_for(write=("t",), **kw)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "checkpoints" / "lora_a").mkdir(parents=True)
    (root / "checkpoints" / "lora_a" / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Q", "r": 16, "lora_alpha": 32}))
    (root / "checkpoints" / "lora_a" / "distill_meta.json").write_text(json.dumps({"val_loss": 1.1, "step": 75}))
    (root / "checkpoints" / "model.pt").write_bytes(b"\0\1\2")
    (root / "data" / "wikipedia").mkdir(parents=True)
    (root / "data" / "wikipedia" / "huge.txt").write_text("secret dump")
    (root / "data" / "qa.jsonl").write_text("\n".join(json.dumps({"question": f"q{i}", "answer": "a" * (i + 1)}) for i in range(10)))
    (root / ".env").write_text("HF_TOKEN=hf_secret")
    (root / ".venv").mkdir()
    (root / ".venv" / "x.py").write_text("print('env')")
    (root / "api.py").write_text("import os\n\ndef serve():\n    return 'distilled'\n")
    (root / "tokenizer.py").write_text("class Tokenizer: pass\n")
    (root / "train.log").write_text(
        "device: cpu\nstep    25 | train_loss 1.50 | val_loss 1.20 | 100.0s\nstep    50 | train_loss 0.80 | val_loss 1.10 | 200.0s\n"
        "step    75 | train_loss 0.20 | val_loss 1.60 | 300.0s\ndone.\n"
    )
    return Context(root.resolve(), (tmp_path / "state").resolve())


def tool(project, feature, name, args=None):
    srv = registry(project)[feature]
    return srv.find(name).call(args or {})


# --------------------------------------------------------------------------- schema and validation


def test_arguments_are_coerced_validated_and_unknown_keys_dropped():
    d = Def("t", "t", lambda a: dict(a), input=(P("n", integer().at_least(1)), P("on", boolean().opt()), P("kind", choice("a", "b").opt())))
    assert d.call({"n": "5", "on": "true", "extra": 1}).text and json.loads(d.call({"n": "5", "on": "true", "extra": 1}).text) == {"n": 5, "on": True}
    assert "Missing required argument 'n'" in d.call({}).text
    assert d.call({"n": 0}).is_error
    assert "one of: a, b" in d.call({"n": 1, "kind": "c"}).text
    assert d.call("not an object").is_error


def test_schema_is_json_schema_with_required_only_for_non_optional():
    d = Def("t", "t", lambda a: None, input=(P("a", string().at_least(2).describe("x")), P("b", integer().opt())))
    s = d.schema()
    assert s["required"] == ["a"] and s["properties"]["a"] == {"type": "string", "description": "x", "minLength": 2}
    assert s["properties"]["b"] == {"type": "integer"}


def test_a_crashing_or_slow_tool_returns_an_error_instead_of_raising():
    srv = echo_server()
    res = srv.find("boom").call({})
    assert res.is_error and "ZeroDivisionError" in res.text
    slow = Def("slow", "s", lambda a: threading.Event().wait(2), timeout=0.05)
    assert "longer than" in slow.call({}).text


def test_lenient_parse_repairs_what_small_models_write():
    assert lenient_parse("") == {}
    assert lenient_parse('{"a": 1}') == {"a": 1}
    assert lenient_parse('```json\n{"a": 1,}\n```') == {"a": 1}
    assert lenient_parse('Sure! {"a": "x"} done') == {"a": "x"}
    with pytest.raises(ValueError):
        lenient_parse("[1, 2]")


# --------------------------------------------------------------------------- host permissions


def test_destructive_tools_are_never_offered():
    names = [d["function"]["name"] for d in host_for(echo_server()).defs]
    assert "t__wipe" not in names and {"t__echo", "t__save"} <= set(names)


def test_a_read_feature_offers_only_tools_that_change_nothing():
    host = Toolbox({"t": echo_server()}).tools_for(read=("t",))
    assert [d["function"]["name"] for d in host.defs] == ["t__echo", "t__boom"]


def test_read_only_mode_removes_writes_except_the_allowed_ones():
    names = lambda h: {d["function"]["name"] for d in h.defs}  # noqa: E731
    assert "t__save" not in names(host_for(echo_server(), read_only=True))
    assert "t__save" in names(host_for(echo_server(), read_only=True, allow_writes={"t__save"}))


def test_unknown_tool_is_reported_to_the_model():
    out = host_for(echo_server()).call_tool("t__nope", {})
    assert not out.ok and "Unknown tool" in out.text


# --------------------------------------------------------------------------- the loop


def run(model, server=None, **kw):
    host = host_for(server or echo_server())
    return run_loop(model, LoopOptions(system="sys", history=[{"role": "user", "content": "hi"}], host=host, retry_delay=0, **kw))


def test_loop_runs_a_tool_then_answers():
    seen = []
    model = Script(use(call("t__echo", {"q": "x"})), say("done"))
    steps = []
    out = run(model, echo_server(seen), on_step=steps.append)
    assert out.reply == "done" and seen == ["x"] and len(out.steps) == 1 and out.steps[0].ok
    tool_msg = model.seen[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1" and '"echo": "x"' in tool_msg["content"]
    assert steps == out.steps


def test_an_identical_read_is_not_paid_for_twice():
    seen = []
    model = Script(use(call("t__echo", {"q": "x"}, "a")), use(call("t__echo", {"q": "x"}, "b")), say("ok"))
    out = run(model, echo_server(seen))
    assert seen == ["x"]  # the tool ran once
    assert "already made this exact call" in model.seen[2]["messages"][-1]["content"]
    assert out.reply == "ok"


def test_a_write_is_never_deduplicated():
    model = Script(use(call("t__save", {}, "a")), use(call("t__save", {}, "b")), say("ok"))
    out = run(model)
    assert [s.write for s in out.steps] == [True, True]
    assert "already made" not in model.seen[2]["messages"][-1]["content"]


def test_the_last_step_has_no_tools_and_asks_for_the_answer():
    model = Script(use(call("t__echo", {"q": "1"}, "a")), use(call("t__echo", {"q": "2"}, "b")), say("final"))
    out = run(model, max_steps=3)
    assert model.seen[0]["tools"] and model.seen[1]["tools"] and model.seen[2]["tools"] == []
    assert "tool budget" in model.seen[2]["messages"][-1]["content"] and out.reply == "final"


def test_the_call_budget_forces_a_final_answer():
    model = Script(use(call("t__echo", {"q": "1"}, "a"), call("t__echo", {"q": "2"}, "b")), say("final"))
    out = run(model, max_calls=2)
    assert model.seen[1]["tools"] == [] and out.reply == "final"


def test_a_dropped_connection_is_retried_then_succeeds():
    out = run(Script(TurnError("drop"), TurnError("drop"), say("ok")))
    assert out.reply == "ok"
    with pytest.raises(TurnError):
        run(Script(TurnError("a"), TurnError("b"), TurnError("c")))


def test_a_non_200_status_comes_back_as_an_error_code():
    out = run(Script(TurnResult(404, detail="model 'x' not found")))
    assert out.error == "model_missing" and "not found" in out.detail and out.reply == ""


def test_bad_json_arguments_are_sent_back_so_the_model_can_fix_them():
    model = Script(use(call("t__echo", "{{nope")), say("recovered"))
    out = run(model)
    assert out.reply == "recovered" and not out.steps[0].ok
    assert "valid JSON" in model.seen[1]["messages"][-1]["content"]


def test_text_before_a_tool_call_is_discarded_and_a_silent_model_still_shows_its_answer():
    discarded, deltas = [], []
    model = Script(use(call("t__echo", {"q": "x"}), text="let me check"), TurnResult(200, "answer"))  # second turn does not stream
    model.turns[1] = say("answer")
    run(model, on_discard=lambda: discarded.append(1), on_delta=deltas.append)
    assert discarded == [1] and deltas == ["answer"]


def test_the_loop_stops_when_asked():
    with pytest.raises(Stopped):
        run(Script(say("x")), should_stop=lambda: True)


# --------------------------------------------------------------------------- the project's tools


@pytest.mark.parametrize("path", [".env", "../x", "/etc/passwd", ".venv/x.py", "data/wikipedia/huge.txt", "checkpoints/model.pt"])
def test_the_sandbox_refuses_secrets_environments_binaries_and_escapes(project, path):
    res = tool(project, "project", "read_file", {"path": path})
    assert res.is_error and "hf_secret" not in res.text


def test_a_symlink_cannot_point_outside_the_project(project, tmp_path):
    (tmp_path / "outside.txt").write_text("outside")
    (project.root / "link.txt").symlink_to(tmp_path / "outside.txt")
    assert tool(project, "project", "read_file", {"path": "link.txt"}).is_error


def test_a_file_called_tokenizer_is_not_mistaken_for_a_secret(project):
    assert "class Tokenizer" in tool(project, "project", "read_file", {"path": "tokenizer.py"}).text


def test_read_file_returns_numbered_lines_and_windows(project):
    res = tool(project, "project", "read_file", {"path": "api.py", "start_line": 3, "max_lines": 1})
    assert "    3  def serve():" in res.text and "of 4" in res.text


def test_list_files_hides_denied_entries(project):
    text = tool(project, "project", "list_files").text
    assert "api.py" in text and ".env" not in text and ".venv" not in text and "wikipedia" not in tool(project, "project", "list_files", {"path": "data"}).text


def test_search_code_finds_matches_with_line_numbers_and_skips_denied_files(project):
    assert "api.py:3: def serve" in tool(project, "project", "search_code", {"pattern": "def serve"}).text
    assert tool(project, "project", "search_code", {"pattern": "print"}).text == "No matches."  # only in .venv
    assert tool(project, "project", "search_code", {"pattern": "("}).is_error


def test_list_checkpoints_reads_the_adapter_details(project):
    items = json.loads(tool(project, "runs", "list_checkpoints").text)
    lora = next(i for i in items if i["name"] == "lora_a")
    assert (lora["kind"], lora["base_model"], lora["lora_rank"], lora["best_val_loss"], lora["best_step"]) == ("LoRA adapter", "Qwen/Q", 16, 1.1, 75)


def test_summarize_training_finds_the_best_step_and_flags_overfitting(project):
    s = json.loads(tool(project, "runs", "summarize_training", {"log": "train.log"}).text)
    assert (s["steps_found"], s["best_val_loss"], s["best_val_step"], s["last_val_loss"]) == (3, 1.1, 50, 1.6)
    assert "overfit" in s["overfitting_hint"] and s["closing_line"] == "done."
    assert tool(project, "runs", "summarize_training", {"log": "api.py"}).is_error  # not a log


def test_dataset_tools_report_counts_and_samples(project):
    stats = json.loads(tool(project, "data", "jsonl_stats", {"path": "data/qa.jsonl"}).text)
    assert stats["records"] == 10 and stats["text_fields"]["answer"]["max_chars"] == 10
    assert len(json.loads(tool(project, "data", "jsonl_sample", {"path": "data/qa.jsonl", "count": 3}).text)) == 3
    assert tool(project, "data", "jsonl_stats", {"path": "api.py"}).is_error
    assert "folder" in tool(project, "data", "dataset_overview").text


def test_wiki_lookup_says_so_when_the_index_is_missing(project, monkeypatch):
    monkeypatch.delenv("WIKI_INDEX", raising=False)
    res = tool(project, "data", "wiki_lookup", {"title": "France"})
    assert res.is_error and "not available" in res.text


def test_wiki_lookup_finds_an_exact_title_in_an_fts5_index(project, tmp_path, monkeypatch):
    import sqlite3

    db = tmp_path / "wiki.db"
    conn = sqlite3.connect(db)
    try:
        conn.execute("CREATE VIRTUAL TABLE articles USING fts5(title, snippet)")
    except sqlite3.OperationalError:
        pytest.skip("SQLite without FTS5")
    conn.executemany("INSERT INTO articles VALUES (?, ?)", [("France", "A country."), ("France national football team", "A team.")])
    conn.commit()
    conn.close()
    monkeypatch.setenv("WIKI_INDEX", str(db))
    assert json.loads(tool(project, "data", "wiki_lookup", {"title": "france"}).text)["snippet"] == "A country."
    miss = json.loads(tool(project, "data", "wiki_lookup", {"title": "Franc"}).text)
    assert miss["found"] is False


def test_memory_remembers_dedupes_lists_and_hides_delete_from_agents(project):
    first = tool(project, "memory", "remember", {"text": "Prefers CPU runs", "kind": "preference"})
    assert not first.is_error and tool(project, "memory", "remember", {"text": "prefers cpu runs"}).text == "Already remembered."
    items = json.loads(tool(project, "memory", "list_memories").text)
    assert len(items) == 1 and items[0]["kind"] == "preference"
    host = Toolbox(registry(project)).tools_for(write=("memory",))
    assert "memory__delete_memory" not in host.index
    assert tool(project, "memory", "delete_memory", {"id": items[0]["id"]}).text == "Deleted."
    assert tool(project, "memory", "delete_memory", {"id": "zzz"}).is_error


# --------------------------------------------------------------------------- MCP


def rpc(server, *requests):
    out, err = io.StringIO(), io.StringIO()
    mcp.serve_stdio(server, io.StringIO("\n".join(json.dumps(r) for r in requests) + "\n"), out, err)
    return {r["id"]: r for r in map(json.loads, out.getvalue().splitlines()) if "id" in r}, err.getvalue()


def test_the_mcp_server_speaks_json_rpc():
    srv = echo_server().without_destructive()
    replies, log = rpc(
        srv,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "echo", "arguments": {"q": "hi"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "echo", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "nope"}},
        {"jsonrpc": "2.0", "id": 6, "method": "ping"},
        {"jsonrpc": "2.0", "id": 7, "method": "bogus"},
    )
    assert "ready (3 tools)" in log
    assert replies[1]["result"]["serverInfo"]["name"] == "t" and replies[1]["result"]["protocolVersion"] == "2025-06-18"
    listed = {t["name"]: t for t in replies[2]["result"]["tools"]}
    assert "wipe" not in listed and listed["echo"]["annotations"]["readOnlyHint"] and not listed["save"]["annotations"]["readOnlyHint"]
    assert json.loads(replies[3]["result"]["content"][0]["text"]) == {"echo": "hi"}
    assert replies[4]["result"]["isError"] is True
    assert replies[5]["error"]["code"] == -32602 and replies[6]["result"] == {} and replies[7]["error"]["code"] == -32601


# --------------------------------------------------------------------------- the model client


class FakeModelServer:
    """An OpenAI-compatible endpoint that streams a canned reply (or fails with a status)."""

    def __init__(self, chunks=None, status=200):
        outer = self
        outer.chunks, outer.status, outer.requests = chunks or [], status, []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, self.headers.get("Authorization"), body))
                self.send_response(outer.status)
                self.send_header("Content-Type", "text/event-stream" if outer.status == 200 else "application/json")
                self.end_headers()
                if outer.status != 200:
                    self.wfile.write(json.dumps({"error": {"message": "does not support tools"}}).encode())
                    return
                for c in outer.chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def model_server():
    servers = []

    def make(*a, **kw):
        servers.append(FakeModelServer(*a, **kw))
        return servers[-1]

    yield make
    for s in servers:
        s.close()


def test_the_client_streams_text_and_assembles_fragmented_tool_calls(model_server):
    fake = model_server([
        {"choices": [{"delta": {"content": "Hel"}}]},
        {"choices": [{"delta": {"content": "lo"}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c9", "function": {"name": "t__echo", "arguments": '{"q"'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ': "x"}'}}]}, "finish_reason": "tool_calls"}]},
    ])
    deltas = []
    res = ChatClient(base_url=fake.url, model="m", api_key="k").turn([{"role": "user", "content": "hi"}], [{"type": "function"}], deltas.append)
    assert (res.status, res.content, deltas) == (200, "Hello", ["Hel", "lo"])
    assert [(c.id, c.name, c.arguments) for c in res.tool_calls] == [("c9", "t__echo", '{"q": "x"}')]
    path, auth, body = fake.requests[0]
    assert path == "/v1/chat/completions" and auth == "Bearer k" and body["model"] == "m" and body["stream"] is True and body["tools"]


def test_the_client_returns_client_errors_and_raises_for_retryable_ones(model_server):
    res = ChatClient(base_url=model_server(status=400).url).turn([], [])
    assert res.status == 400 and "does not support tools" in res.detail
    with pytest.raises(TurnError):
        ChatClient(base_url=model_server(status=503).url).turn([], [])
    with pytest.raises(TurnError):
        ChatClient(base_url="http://127.0.0.1:1/v1", timeout=1).turn([], [])


# --------------------------------------------------------------------------- agents and routing


def roles(messages):
    return messages[0]["content"]


def guide_script(project_ctx=None):
    """A fake model that behaves like the guide, then like the Runs specialist, depending on who is asking."""
    state = {"guide": 0, "runs": 0}

    def turn(messages, tools, on_delta):
        sys = roles(messages)
        if "Your role: Guide" in sys:
            state["guide"] += 1
            if state["guide"] == 1:
                return use(call("ask_runs", {"request": "Summarise train.log"}))
            text = "The run overfit: " + messages[-1]["content"][:80]
            if on_delta:
                on_delta(text)
            return say(text)
        state["runs"] += 1
        if state["runs"] == 1:
            return use(call("runs__summarize_training", {"log": "train.log"}))
        return say("Best validation loss 1.1 at step 50, then it overfit.")

    return turn


def test_the_guide_asks_a_specialist_and_relays_the_answer(project):
    events = []
    out = run_agent(
        guide_script(), [{"role": "user", "content": "How did training go?"}], ctx=project, today="2026-01-01",
        cb=Callbacks(on_agent=lambda a: events.append(a), on_working=lambda t: events.append(t)),
    )
    assert out.agent == "concierge" and out.trail == ["runs"]
    assert "Best validation loss 1.1 at step 50" in out.result.reply
    assert events[:3] == ["concierge", "runs", "Summarising training"] or "runs" in events
    assert [s.label for s in out.result.steps] == ["Runs answered"]


def test_a_specialist_can_be_addressed_directly_and_unknown_agents_are_rejected(project):
    model = Script(say("hello"))
    out = run_agent(model, [{"role": "user", "content": "hi"}], agent="data", ctx=project)
    assert out.result.reply == "hello" and "Your role: Corpus" in model.seen[0]["messages"][0]["content"]
    assert "data__jsonl_stats" in model.seen[0]["tools"] and "ask_runs" not in model.seen[0]["tools"]
    with pytest.raises(ValueError):
        run_agent(model, [], agent="nobody", ctx=project)


def test_memories_are_put_in_the_system_prompt(project):
    tool(project, "memory", "remember", {"text": "Uses a CPU-only laptop"})
    model = Script(say("ok"))
    run_agent(model, [{"role": "user", "content": "hi"}], agent="code", ctx=project)
    assert "Uses a CPU-only laptop" in model.seen[0]["messages"][0]["content"]


def test_read_only_mode_withholds_remember(project):
    model = Script(say("ok"))
    run_agent(model, [{"role": "user", "content": "hi"}], agent="code", ctx=project, read_only=True)
    assert "memory__remember" not in model.seen[0]["tools"] and "memory__list_memories" in model.seen[0]["tools"]


@pytest.fixture
def api_client(project, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agent import router as router_module

    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(project.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(project.state_dir))
    monkeypatch.setattr(router_module, "ChatClient", lambda: type("C", (), {"turn": staticmethod(guide_script())})())
    app = FastAPI()
    app.include_router(router_module.router)
    return TestClient(app)


def sse(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_post_agent_streams_events_and_ends_with_done(api_client):
    res = api_client.post("/agent", json={"messages": [{"role": "user", "content": "How did training go?"}]})
    events = sse(res)
    kinds = [e["type"] for e in events]
    assert res.status_code == 200 and kinds[-1] == "done" and "agent" in kinds and "delta" in kinds and "step" in kinds
    done = events[-1]
    assert done["trail"] == ["runs"] and "overfit" in done["reply"]


def test_post_agent_validates_the_request(api_client):
    assert api_client.post("/agent", json={"messages": []}).status_code == 422
    assert api_client.post("/agent", json={"messages": [{"role": "system", "content": "x"}]}).status_code == 422
    assert api_client.post("/agent", json={"messages": [{"role": "user", "content": "x"}], "agent": "nobody"}).status_code == 400
    assert {a["id"] for a in api_client.get("/agent/agents").json()} == {"concierge", "runs", "data", "code"}


def test_post_agent_reports_an_unreachable_model_as_an_error_event(project, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agent import router as router_module

    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(project.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(project.state_dir))
    monkeypatch.setattr(router_module, "ChatClient", lambda: ChatClient(base_url="http://127.0.0.1:1/v1", timeout=1))
    monkeypatch.setattr("agent.loop.time.sleep", lambda s: None)
    app = FastAPI()
    app.include_router(router_module.router)
    events = sse(TestClient(app).post("/agent", json={"messages": [{"role": "user", "content": "hi"}]}))
    assert events[-1]["type"] == "error" and events[-1]["code"] == "unavailable"
