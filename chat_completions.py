"""An OpenAI-compatible chat API for the distilled model: POST /v1/chat/completions and GET /v1/models.

This lets any client that speaks the standard chat-completions protocol use the distilled
Qwen2.5-1.5B + LoRA model as a plain chat model. Daymark's "Distilled Qwen" provider is one:
point DISTILL_LLM_BASE_URL at http://127.0.0.1:8000/v1.

Tool calling: a request with `tools` is rendered through the model's chat template (Qwen writes calls as
<tool_call>{...}</tool_call>), and the reply's calls are parsed into standard `tool_calls`. Unless
CHAT_COMPACT=off, such a request is first compacted (tool_calling.compact_tools / compact_system): Daymark's
~10,000-character agent prompts and full schemas would take minutes of CPU prompt processing, and the
tool-calling adapter (finetune_tools.py) is trained on exactly the compact form. The base model's tool
skill is limited; the plain Q&A adapter's is worse. Evaluate with eval_tools.py before relying on it.
A call's arguments are repaired against the tool's real schema (tool_calling.repair_arguments): empty optional values,
unknown arguments and a time on a date are dropped, enum case and numbers written as text are fixed. Nothing is invented.

Generation sits behind a small Engine interface so the HTTP layer can be tested with a fake model;
TransformersEngine is the real one, built on the model api.py already loads.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Iterator, Protocol

import tool_calling as tc
from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MODEL_NAME = "distill-lora"
DEFAULT_MAX_TOKENS = 256
MAX_NEW_TOKENS = 512  # a CPU writes a few tokens a second: a hard cap keeps one request bounded
MAX_PROMPT_TOKENS = int(os.environ.get("CHAT_MAX_PROMPT_TOKENS") or 6000)
TOOL_RESULT_CHARS = 3000  # a longer tool result is cut (a real task list can run to thousands of tokens, minutes of CPU prompt processing)


@dataclass
class Generation:
    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"


class Engine(Protocol):
    def ready(self) -> bool: ...

    def count_tokens(self, messages: list[dict], tools: list[dict] | None = None) -> int: ...

    def generate(self, messages: list[dict], tools: list[dict] | None, max_new_tokens: int, temperature: float) -> Generation: ...

    def stream(self, messages: list[dict], tools: list[dict] | None, max_new_tokens: int, temperature: float, stop: threading.Event) -> Iterator["str | Generation"]:
        """Yield text pieces as they are produced, then one final Generation."""
        ...


# --------------------------------------------------------------------------- the real engine


class TransformersEngine:
    """Generation on the model and tokenizer api.py keeps in `state` (one request at a time, behind `lock`)."""

    def __init__(self, state: dict, lock: threading.Lock, prompt_ids: Callable):
        self.state, self.lock, self.prompt_ids = state, lock, prompt_ids

    def ready(self) -> bool:
        return "model" in self.state

    def count_tokens(self, messages: list[dict], tools: list[dict] | None = None) -> int:
        return int(self.prompt_ids(self.state["tokenizer"], messages, tools).shape[1])

    def _kwargs(self, tokenizer, max_new_tokens: int, temperature: float) -> dict:
        kw = {"max_new_tokens": max_new_tokens, "pad_token_id": tokenizer.eos_token_id}
        if temperature > 0.01:
            kw.update(do_sample=True, temperature=min(temperature, 1.5), top_p=0.9)
        else:
            kw["do_sample"] = False
        return kw

    def generate(self, messages, tools, max_new_tokens, temperature) -> Generation:
        import torch

        tokenizer, model = self.state["tokenizer"], self.state["model"]
        ids = self.prompt_ids(tokenizer, messages, tools)
        with self.lock, torch.no_grad():
            out = model.generate(ids, **self._kwargs(tokenizer, max_new_tokens, temperature))
        new = out[0, ids.shape[1]:]
        text = tokenizer.decode(new, skip_special_tokens=True).strip()
        n = int(new.shape[0])
        return Generation(text, int(ids.shape[1]), n, "length" if n >= max_new_tokens else "stop")

    def stream(self, messages, tools, max_new_tokens, temperature, stop: threading.Event):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        tokenizer, model = self.state["tokenizer"], self.state["model"]
        ids = self.prompt_ids(tokenizer, messages, tools)
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        class Cancelled(StoppingCriteria):  # a client that went away must not keep the CPU busy
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device)

        done: dict = {}

        def run() -> None:
            try:
                with self.lock, torch.no_grad():
                    out = model.generate(
                        ids, streamer=streamer, stopping_criteria=StoppingCriteriaList([Cancelled()]),
                        **self._kwargs(tokenizer, max_new_tokens, temperature),
                    )
                done["n"] = int(out.shape[1] - ids.shape[1])
            except Exception as e:  # noqa: BLE001 - surface it to the stream instead of dying silently
                done["error"] = e
                streamer.end()

        thread = threading.Thread(target=run, daemon=True, name="chat-generate")
        thread.start()
        text = []
        for piece in streamer:
            text.append(piece)
            yield piece
        thread.join()
        if "error" in done:
            raise done["error"]
        n = done.get("n", 0)
        yield Generation("".join(text), int(ids.shape[1]), n, "length" if n >= max_new_tokens else "stop")


# --------------------------------------------------------------------------- the HTTP layer


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: "str | list | None" = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")  # tools, response_format, top_p... are accepted and ignored
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1, max_length=100)
    tools: list[dict] | None = None
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = None


def normalize(messages: list[ChatMessage]) -> list[dict]:
    """Plain messages the chat template understands. Content parts are joined. An assistant message's tool_calls
    keep their shape but get their arguments as an object (the template writes them with tojson, and OpenAI
    sends a JSON string). A `tool` message stays a tool message: the template shows it to the model as a
    <tool_response>. An unknown role is shown as a user turn."""
    out = []
    for m in messages:
        content = m.content
        if isinstance(content, list):
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        role = m.role if m.role in ("system", "user", "assistant", "tool") else "user"
        msg: dict = {"role": role, "content": content or ""}
        raw_calls = (m.model_extra or {}).get("tool_calls")
        if role == "assistant" and raw_calls:
            calls = []
            for c in raw_calls:
                fn = c.get("function", c) if isinstance(c, dict) else {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args or "{}")
                    except ValueError:
                        args = {}
                calls.append({"type": "function", "function": {"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {}}})
            msg["tool_calls"] = calls
        out.append(msg)
    return out


def compaction_on() -> bool:
    return os.environ.get("CHAT_COMPACT", "on").lower() != "off"


def prepare(messages: list[dict], tools: list[dict] | None) -> tuple[list[dict], list[dict] | None, bool]:
    """Compact an agent request (tools present): shorter tool schemas and system prompt. Returns the messages, the
    tools, and whether anything was compacted."""
    if not tools or not compaction_on():
        return messages, tools or None, False
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0]["role"] == "system":
        msgs[0]["content"] = tc.compact_system(msgs[0]["content"])
    for m in msgs:
        if m["role"] == "tool" and len(m["content"]) > TOOL_RESULT_CHARS:
            m["content"] = m["content"][:TOOL_RESULT_CHARS] + f"\n[Result cut at {TOOL_RESULT_CHARS} characters.]"
    return msgs, tc.compact_tools(tools), True


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error", "code": code}}, status_code=status)


def make_router(engine: Engine, model_name: str | None = None) -> APIRouter:
    name = model_name or os.environ.get("DISTILL_MODEL_NAME") or DEFAULT_MODEL_NAME
    router = APIRouter(tags=["openai-compatible"])

    @router.get("/v1/models")
    def models() -> dict:
        return {"object": "list", "data": [{"id": name, "object": "model", "created": 0, "owned_by": "local"}]}

    @router.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        if not engine.ready():
            return _error(503, "The model is still loading.", "model_loading")
        messages, tools, compacted = prepare(normalize(req.messages), req.tools)
        schemas = {t["function"]["name"]: t["function"].get("parameters") or {} for t in (req.tools or []) if isinstance(t.get("function"), dict)}  # the FULL schemas: calls are repaired against them
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        first_turn = bool(messages) and messages[-1]["role"] == "user"  # no tool result yet: the guide's safety net (route_fallback) applies only here
        offered_names = set(schemas)
        extra = req.model_extra or {}
        max_new = min(req.max_tokens or extra.get("max_completion_tokens") or DEFAULT_MAX_TOKENS, MAX_NEW_TOKENS)
        temperature = float(req.temperature or 0.0)
        prompt_tokens = engine.count_tokens(messages, tools)
        if prompt_tokens > MAX_PROMPT_TOKENS:
            return _error(400, f"The conversation is {prompt_tokens} tokens; this model accepts at most {MAX_PROMPT_TOKENS}.", "context_length_exceeded")
        headers = {"X-Prompt-Compacted": "true"} if compacted else {}
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

        if not req.stream:
            gen = engine.generate(messages, tools, max_new, temperature)
            content, calls = tc.parse_tool_calls(gen.text) if tools else (gen.text, [])
            calls = [tc.fill_request(tc.repair_call(c, schemas), schemas, last_user) for c in calls]
            if tools and first_turn and not calls and (fb := tc.route_fallback(last_user, offered_names)):
                content, calls = "", [fb]  # the guide answered from memory; the request is clearly about one specialist
            message: dict = {"role": "assistant", "content": content}
            finish = gen.finish_reason
            if calls:
                message["tool_calls"] = [{k: v for k, v in c.items() if k != "index"} for c in tc.to_openai_calls(calls)]
                finish = "tool_calls"
            body = {
                "id": cid, "object": "chat.completion", "created": created, "model": name,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": gen.prompt_tokens, "completion_tokens": gen.completion_tokens, "total_tokens": gen.prompt_tokens + gen.completion_tokens},
            }
            return JSONResponse(body, headers=headers)

        def chunk(delta: dict, finish: str | None = None) -> str:
            payload = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": name,
                       "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        def events() -> Iterator[str]:
            stop = threading.Event()
            flt = tc.ToolCallFilter() if tools else None
            try:
                yield chunk({"role": "assistant", "content": ""})
                final = None
                for item in engine.stream(messages, tools, max_new, temperature, stop):
                    if isinstance(item, Generation):
                        final = item
                    elif item:
                        text = flt.feed(item) if flt else item
                        if text:
                            yield chunk({"content": text})
                finish = final.finish_reason if final else "stop"
                if flt:
                    tail, calls = flt.finish()
                    calls = [tc.fill_request(tc.repair_call(c, schemas), schemas, last_user) for c in calls]
                    if first_turn and not calls and (fb := tc.route_fallback(last_user, offered_names)):
                        tail, calls = "", [fb]
                    if tail:
                        yield chunk({"content": tail})
                    if calls:
                        yield chunk({"tool_calls": tc.to_openai_calls(calls)})
                        finish = "tool_calls"
                yield chunk({}, finish)
            except Exception as e:  # noqa: BLE001 - a clean error event, so the client can retry
                yield f"data: {json.dumps({'error': {'message': f'{type(e).__name__}: {e}'[:300]}})}\n\n"
            finally:
                stop.set()  # the client went away or the stream ended: stop generating
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", **headers})

    return router
