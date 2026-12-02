"""Tests for the OpenAI-compatible chat API: the HTTP layer with a fake engine, and the real generation
path with a tiny random Qwen2 model (the tokenizer comes from the local Hugging Face cache)."""
import json
import threading

import pytest

pytest.importorskip("httpx")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from chat_completions import Generation, TransformersEngine, make_router  # noqa: E402


class FakeEngine:
    def __init__(self, pieces=("Hel", "lo"), ready=True, tokens=5, boom=None):
        self.pieces, self._ready, self.tokens, self.boom = list(pieces), ready, tokens, boom
        self.calls, self.stop, self.tools = [], None, None

    def ready(self):
        return self._ready

    def count_tokens(self, messages, tools=None):
        return self.tokens

    def generate(self, messages, tools, max_new_tokens, temperature):
        self.calls.append((messages, max_new_tokens, temperature))
        self.tools = tools
        return Generation("".join(self.pieces), self.tokens, 2, "stop")

    def stream(self, messages, tools, max_new_tokens, temperature, stop):
        self.calls.append((messages, max_new_tokens, temperature))
        self.stop, self.tools = stop, tools
        for p in self.pieces:
            yield p
        if self.boom:
            raise self.boom
        yield Generation("".join(self.pieces), self.tokens, 2, "length")


def client_for(engine, name=None):
    app = FastAPI()
    app.include_router(make_router(engine, name))
    return TestClient(app)


def events(response):
    out = []
    for line in response.text.splitlines():
        if line.startswith("data: "):
            out.append(line[6:] if line[6:] == "[DONE]" else json.loads(line[6:]))
    return out


BODY = {"model": "anything", "messages": [{"role": "user", "content": "hi"}]}


def test_a_chat_completion_has_the_standard_shape():
    eng = FakeEngine()
    res = client_for(eng).post("/v1/chat/completions", json=BODY)
    data = res.json()
    assert res.status_code == 200 and data["object"] == "chat.completion" and data["model"] == "distill-lora"
    assert data["choices"][0] == {"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}
    assert data["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    assert eng.calls[0] == ([{"role": "user", "content": "hi"}], 256, 0.0)


def test_streaming_sends_a_role_chunk_content_chunks_a_finish_chunk_and_done():
    eng = FakeEngine()
    res = client_for(eng).post("/v1/chat/completions", json={**BODY, "stream": True})
    ev = events(res)
    assert res.headers["content-type"].startswith("text/event-stream") and ev[-1] == "[DONE]"
    assert ev[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert [e["choices"][0]["delta"]["content"] for e in ev[1:3]] == ["Hel", "lo"]
    assert ev[3]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "length"}
    assert all(e["object"] == "chat.completion.chunk" for e in ev[:-1]) and eng.stop.is_set()  # generation is told to stop when the stream ends


def test_a_mid_stream_failure_is_an_error_event_followed_by_done():
    ev = events(client_for(FakeEngine(boom=RuntimeError("out of memory"))).post("/v1/chat/completions", json={**BODY, "stream": True}))
    assert "out of memory" in ev[-2]["error"]["message"] and ev[-1] == "[DONE]"


SYS = "Prefix.\n\nYour role: Wins agent: log wins.\n\nToday is 2026-11-27."
TOOLS = [{"type": "function", "function": {"name": "wins__log_win", "description": "Log a win by hand, optionally for a goal. Extra detail here.",
          "parameters": {"type": "object", "properties": {"text": {"type": "string", "minLength": 1, "maxLength": 200}}, "required": ["text"]}}}]
CALL_TEXT = 'Logging it.\n<tool_call>\n{"name": "wins__log_win", "arguments": {"text": "Shipped"}}\n</tool_call>'


def test_a_tool_request_is_compacted_before_the_model_sees_it():
    eng = FakeEngine()
    res = client_for(eng).post("/v1/chat/completions", json={"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "hi"}], "tools": TOOLS})
    assert res.headers["x-prompt-compacted"] == "true"
    assert eng.calls[0][0][0]["content"].endswith("Your role: Wins agent: log wins.\n\nToday is 2026-11-27.") and "Prefix." not in eng.calls[0][0][0]["content"]
    fn = eng.tools[0]["function"]
    assert fn["description"] == "Log a win by hand, optionally for a goal." and fn["parameters"]["properties"]["text"] == {"type": "string"}


def test_compaction_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("CHAT_COMPACT", "off")
    eng = FakeEngine()
    res = client_for(eng).post("/v1/chat/completions", json={"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "hi"}], "tools": TOOLS})
    assert "x-prompt-compacted" not in res.headers and eng.calls[0][0][0]["content"] == SYS and eng.tools == TOOLS


def test_a_requests_without_tools_is_never_compacted():
    eng = FakeEngine()
    res = client_for(eng).post("/v1/chat/completions", json={"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": "hi"}]})
    assert "x-prompt-compacted" not in res.headers and eng.calls[0][0][0]["content"] == SYS and eng.tools is None


def test_the_models_tool_call_becomes_openai_tool_calls():
    res = client_for(FakeEngine(pieces=[CALL_TEXT])).post("/v1/chat/completions", json={**BODY, "tools": TOOLS})
    choice = res.json()["choices"][0]
    call = choice["message"]["tool_calls"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "Logging it."
    assert call["type"] == "function" and call["id"].startswith("call_") and "index" not in call
    assert call["function"]["name"] == "wins__log_win" and json.loads(call["function"]["arguments"]) == {"text": "Shipped"}


def test_text_that_is_not_a_tool_call_stays_text_even_when_tools_are_offered():
    res = client_for(FakeEngine(pieces=["Hello ", "there."])).post("/v1/chat/completions", json={**BODY, "tools": TOOLS})
    choice = res.json()["choices"][0]
    assert choice["message"]["content"] == "Hello there." and "tool_calls" not in choice["message"] and choice["finish_reason"] == "stop"


def test_a_streamed_tool_call_arrives_whole_and_is_never_shown_as_text():
    pieces = ["Logging it.\n<tool", "_call>\n{\"name\": \"wins__log_win\", ", "\"arguments\": {\"text\": \"Shipped\"}}\n</tool_call>"]
    ev = events(client_for(FakeEngine(pieces=pieces)).post("/v1/chat/completions", json={**BODY, "tools": TOOLS, "stream": True}))
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1])
    assert text == "Logging it.\n" and "<tool" not in text
    calls = [e["choices"][0]["delta"]["tool_calls"] for e in ev[:-1] if "tool_calls" in e["choices"][0]["delta"]]
    assert len(calls) == 1 and calls[0][0]["index"] == 0 and calls[0][0]["function"]["name"] == "wins__log_win"
    assert json.loads(calls[0][0]["function"]["arguments"]) == {"text": "Shipped"} and ev[-2]["choices"][0]["finish_reason"] == "tool_calls" and ev[-1] == "[DONE]"


def test_a_stream_that_only_looks_like_a_call_is_returned_as_text():
    ev = events(client_for(FakeEngine(pieces=["a <tool_call> not json"])).post("/v1/chat/completions", json={**BODY, "tools": TOOLS, "stream": True}))
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in ev[:-1]) == "a <tool_call> not json"


def test_tool_history_reaches_the_template_in_its_own_shape():
    eng = FakeEngine()
    client_for(eng).post("/v1/chat/completions", json={"messages": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "wins__log_win", "arguments": "{\"text\": \"x\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "logged"},
    ]})
    assert eng.calls[0][0] == [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "ab"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "wins__log_win", "arguments": {"text": "x"}}}]},
        {"role": "tool", "content": "logged"},
    ]


def test_length_and_temperature_settings_are_bounded():
    eng = FakeEngine()
    c = client_for(eng)
    c.post("/v1/chat/completions", json={**BODY, "max_tokens": 9999, "temperature": 0.7})
    c.post("/v1/chat/completions", json={**BODY, "max_completion_tokens": 40})
    assert eng.calls[0][1:] == (512, 0.7) and eng.calls[1][1] == 40


def test_errors_use_the_openai_error_shape():
    c = client_for(FakeEngine(ready=False))
    res = c.post("/v1/chat/completions", json=BODY)
    assert res.status_code == 503 and res.json()["error"]["code"] == "model_loading"
    res = client_for(FakeEngine(tokens=9000)).post("/v1/chat/completions", json=BODY)
    assert res.status_code == 400 and res.json()["error"]["code"] == "context_length_exceeded"
    assert client_for(FakeEngine()).post("/v1/chat/completions", json={"messages": []}).status_code == 422


def test_models_lists_the_model_name(monkeypatch):
    assert client_for(FakeEngine()).get("/v1/models").json()["data"][0]["id"] == "distill-lora"
    monkeypatch.setenv("DISTILL_MODEL_NAME", "from-env")
    assert client_for(FakeEngine()).get("/v1/models").json()["data"][0]["id"] == "from-env"
    assert client_for(FakeEngine(), "explicit").get("/v1/models").json()["data"][0]["id"] == "explicit"


# --------------------------------------------------------------------------- the real engine on a tiny model


@pytest.fixture(scope="module")
def tiny_engine():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
    except Exception:  # noqa: BLE001 - the tokenizer is not in the local cache
        pytest.skip("Qwen2.5 tokenizer is not cached locally")
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=256,
    )
    model = transformers.Qwen2ForCausalLM(cfg)
    model.train(False)  # inference mode, as api.py's lifespan does

    import api

    return TransformersEngine({"model": model, "tokenizer": tok}, threading.Lock(), api._prompt_ids)


MSGS = [{"role": "user", "content": "What is an ERP?"}]


def test_the_real_engine_generates_and_counts_tokens(tiny_engine):
    assert tiny_engine.ready() and tiny_engine.count_tokens(MSGS) > 5
    gen = tiny_engine.generate(MSGS, None, 6, 0.0)
    assert gen.prompt_tokens == tiny_engine.count_tokens(MSGS) and 1 <= gen.completion_tokens <= 6
    assert gen.finish_reason == ("length" if gen.completion_tokens >= 6 else "stop")
    again = tiny_engine.generate(MSGS, None, 6, 0.0)  # greedy: the same prompt gives the same text
    assert again.text == gen.text


def test_the_real_engine_streams_pieces_that_add_up_to_the_final_text(tiny_engine):
    items = list(tiny_engine.stream(MSGS, None, 6, 0.0, threading.Event()))
    pieces, final = items[:-1], items[-1]
    assert isinstance(final, Generation) and "".join(pieces).strip() == final.text.strip() and final.completion_tokens <= 6


def test_a_cancelled_stream_stops_generating_early(tiny_engine):
    stop = threading.Event()
    stop.set()
    final = list(tiny_engine.stream(MSGS, None, 100, 0.0, stop))[-1]
    assert final.completion_tokens < 100


def test_the_real_app_serves_the_endpoint_end_to_end_on_the_tiny_model(tiny_engine):
    import api

    paths = api.app.openapi()["paths"]
    assert "/v1/chat/completions" in paths and "/v1/models" in paths
    c = client_for(tiny_engine)
    data = c.post("/v1/chat/completions", json={**BODY, "max_tokens": 4}).json()
    assert data["choices"][0]["message"]["role"] == "assistant" and data["usage"]["completion_tokens"] <= 4
    ev = events(c.post("/v1/chat/completions", json={**BODY, "max_tokens": 4, "stream": True}))
    assert ev[-1] == "[DONE]" and ev[-2]["choices"][0]["finish_reason"] in ("stop", "length")


def test_the_real_template_renders_tools_and_tool_history_and_the_output_round_trips(tiny_engine):
    tok = tiny_engine.state["tokenizer"]
    msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Log a win: shipped"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "wins__log_win", "arguments": {"text": "shipped"}}}]},
            {"role": "tool", "content": "logged"}]
    text = tok.apply_chat_template(msgs, tools=TOOLS, add_generation_prompt=True, tokenize=False)
    assert "<tools>" in text and "wins__log_win" in text and "<tool_response>\nlogged\n</tool_response>" in text
    called = text[text.rindex("<tool_call>"):text.rindex("</tool_call>") + len("</tool_call>")]  # the call in the history, not the instruction text
    assert tc_parse(called)[1] == [{"name": "wins__log_win", "arguments": {"text": "shipped"}}]  # what the template writes, the parser reads
    assert tiny_engine.count_tokens(msgs[:2], TOOLS) > tiny_engine.count_tokens(msgs[:2])


def tc_parse(text):
    import tool_calling

    return tool_calling.parse_tool_calls(text)


def test_the_apps_own_wiring_serves_chat_and_tool_requests(tiny_engine):
    """Through api.app itself (its engine, its lambda, its model state), not a hand-built engine: this is the path that
    crashed when the engine gained a `tools` argument and api.py's wiring was not updated."""
    import api

    api._state.update(tiny_engine.state)
    try:
        c = TestClient(api.app)
        plain = c.post("/v1/chat/completions", json={**BODY, "max_tokens": 3})
        assert plain.status_code == 200 and plain.json()["choices"][0]["message"]["role"] == "assistant"
        with_tools = c.post("/v1/chat/completions", json={**BODY, "tools": TOOLS, "max_tokens": 3})
        assert with_tools.status_code == 200 and with_tools.headers["x-prompt-compacted"] == "true"
        assert events(c.post("/v1/chat/completions", json={**BODY, "tools": TOOLS, "max_tokens": 3, "stream": True}))[-1] == "[DONE]"
    finally:
        api._state.clear()


def test_a_long_tool_result_is_cut_before_the_model_sees_it():
    eng = FakeEngine()
    long_result = "x" * 5000
    client_for(eng).post("/v1/chat/completions", json={"messages": [
        {"role": "user", "content": "list my tasks"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "wins__log_win", "arguments": "{}"}}]},
        {"role": "tool", "content": long_result}], "tools": TOOLS})
    sent = eng.calls[0][0][-1]["content"]
    assert len(sent) < 3100 and sent.startswith("x" * 3000) and "[Result cut at 3000 characters.]" in sent


def test_the_base_model_can_be_served_with_no_adapter(tiny_engine, tmp_path, monkeypatch):
    import api

    tiny_engine.state["model"].save_pretrained(tmp_path)
    tiny_engine.state["tokenizer"].save_pretrained(tmp_path)
    monkeypatch.setattr(api, "ADAPTER_PATH", "none")
    monkeypatch.setenv("DISTILL_BASE_MODEL", str(tmp_path))
    tokenizer, model, base = api._load_model()
    assert base == str(tmp_path) and not hasattr(model, "peft_config") and tokenizer.eos_token_id is not None


def test_the_servers_tool_calls_are_repaired_against_the_requests_full_schema():
    text = '<tool_call>\n{"name": "wins__log_win", "arguments": {"text": "Shipped", "goal": "", "extra": 1}}\n</tool_call>'
    res = client_for(FakeEngine(pieces=[text])).post("/v1/chat/completions", json={**BODY, "tools": WINS_TOOLS})
    args = json.loads(res.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    assert args == {"text": "Shipped"}
    ev = events(client_for(FakeEngine(pieces=[text])).post("/v1/chat/completions", json={**BODY, "tools": WINS_TOOLS, "stream": True}))
    streamed = [e["choices"][0]["delta"]["tool_calls"][0] for e in ev[:-1] if "tool_calls" in e["choices"][0]["delta"]][0]
    assert json.loads(streamed["function"]["arguments"]) == {"text": "Shipped"}


WINS_TOOLS = [{"type": "function", "function": {"name": "wins__log_win", "description": "Log a win.", "parameters": {
    "type": "object", "properties": {"text": {"type": "string", "minLength": 1}, "goal": {"anyOf": [{"type": "string"}, {"type": "number"}]}}, "required": ["text"]}}}]


ASK_TOOLS = [{"type": "function", "function": {"name": "ask_web", "description": "Ask Scout.", "parameters": {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}}}]


def test_sols_ask_calls_are_renamed_and_carry_the_users_request():
    text = '<tool_call>\n{"name": "web", "arguments": {}}\n</tool_call>'
    res = client_for(FakeEngine(pieces=[text])).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "latest news on the UK graduate route"}], "tools": ASK_TOOLS})
    call = res.json()["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "ask_web" and json.loads(call["arguments"]) == {"request": "latest news on the UK graduate route"}
    ev = events(client_for(FakeEngine(pieces=[text])).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "latest news"}], "tools": ASK_TOOLS, "stream": True}))
    streamed = [e["choices"][0]["delta"]["tool_calls"][0] for e in ev[:-1] if "tool_calls" in e["choices"][0]["delta"]][0]
    assert streamed["function"]["name"] == "ask_web" and json.loads(streamed["function"]["arguments"]) == {"request": "latest news"}


COURSES_TOOLS = ASK_TOOLS + [{"type": "function", "function": {"name": "ask_courses", "description": "Ask Sage.", "parameters": {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]}}}]
REFUSAL = "I'm sorry, but I currently don't have access to information about lectures or classes."


def test_a_guide_that_refuses_a_clear_request_is_given_the_handoff():
    res = client_for(FakeEngine(pieces=[REFUSAL])).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "what lectures do I have today?"}], "tools": COURSES_TOOLS})
    choice = res.json()["choices"][0]
    call = choice["message"]["tool_calls"][0]["function"]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "" and call["name"] == "ask_courses"
    assert json.loads(call["arguments"]) == {"request": "what lectures do I have today?"}
    ev = events(client_for(FakeEngine(pieces=[REFUSAL])).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "do I have classes tomorrow"}], "tools": COURSES_TOOLS, "stream": True}))
    streamed = [e["choices"][0]["delta"]["tool_calls"][0] for e in ev[:-1] if "tool_calls" in e["choices"][0]["delta"]]
    assert streamed and streamed[0]["function"]["name"] == "ask_courses" and ev[-2]["choices"][0]["finish_reason"] == "tool_calls"


def test_the_safety_net_stays_out_of_the_way_after_a_tool_result_and_for_chatter():
    after = {"messages": [{"role": "user", "content": "what lectures do I have today?"},
                          {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "ask_courses", "arguments": "{}"}}]},
                          {"role": "tool", "content": "You have no lectures today."}], "tools": COURSES_TOOLS}
    answer = client_for(FakeEngine(pieces=["You have no lectures today."])).post("/v1/chat/completions", json=after).json()["choices"][0]
    assert answer["finish_reason"] == "stop" and "tool_calls" not in answer["message"]     # the final answer is not turned into another call
    hello = client_for(FakeEngine(pieces=["Hello!"])).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "tools": COURSES_TOOLS}).json()["choices"][0]
    assert hello["message"]["content"] == "Hello!" and "tool_calls" not in hello["message"]
