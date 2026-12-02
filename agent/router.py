"""POST /agent: the agents over HTTP, streamed as Server-Sent Events (the shape of Daymark's streaming agent endpoint).

Events (one JSON object per `data:` line):
    {"type": "agent",   "id": "runs", "label": "Runs"}        who is answering now (a handoff)
    {"type": "working", "text": "Looking through checkpoints"} a tool call is running
    {"type": "step",    "label": "...", "ok": true, "write": false}
    {"type": "delta",   "text": "..."}                         the answer, as it is written
    {"type": "discard"}                                          drop the text so far: it was thinking aloud before a tool call
    {"type": "done",    "agent": "...", "reply": "...", "steps": [...], "trail": ["runs"]}
    {"type": "error",   "code": "...", "detail": "..."}

The model is reached with the AGENT_* environment (see client.py). Inside Docker, `127.0.0.1` is the
container itself: set AGENT_BASE_URL=http://host.docker.internal:11434/v1 to reach Ollama on the host.
"""
from __future__ import annotations

import asyncio
import json
import queue
import threading
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .auth import require_token
from .client import ChatClient
from .loop import Stopped
from .runtime import Callbacks, agent_ids, agent_label, run_agent
from .types import TurnError

# /agent spends model calls and reads data for whoever calls it: gated by AGENT_API_TOKEN (see auth.py).
router = APIRouter(tags=["agent"], dependencies=[Depends(require_token)])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class AgentRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=40)
    agent: str = "auto"  # "auto" = the guide, or one of GET /agent/agents
    read_only: bool = False
    max_steps: int | None = Field(default=None, ge=1, le=30)


@router.get("/agent/agents")
def list_agents() -> list[dict]:
    return [{"id": a, "label": agent_label(a)} for a in agent_ids()]


@router.post("/agent")
def ask_agent(req: AgentRequest) -> StreamingResponse:
    if req.agent != "auto" and req.agent not in agent_ids():
        raise HTTPException(400, f"Unknown agent. Choose one of: auto, {', '.join(agent_ids())}")
    events: queue.Queue = queue.Queue()
    stop = threading.Event()
    client = ChatClient()
    client.should_stop = stop.is_set

    def worker() -> None:
        cb = Callbacks(
            on_agent=lambda a: events.put({"type": "agent", "id": a, "label": agent_label(a)}),
            on_delta=lambda t: events.put({"type": "delta", "text": t}),
            on_working=lambda t: events.put({"type": "working", "text": t}),
            on_step=lambda s: events.put({"type": "step", **s.to_dict()}),
            on_discard=lambda: events.put({"type": "discard"}),
            should_stop=stop.is_set,
        )
        try:
            out = run_agent(
                client.turn,
                [m.model_dump() for m in req.messages],
                agent=req.agent,
                read_only=req.read_only,
                max_steps=req.max_steps,
                cb=cb,
            )
            if out.result.error:
                events.put({"type": "error", "code": out.result.error, "detail": out.result.detail})
            else:
                events.put({"type": "done", "agent": out.agent, "reply": out.result.reply,
                            "steps": [s.to_dict() for s in out.result.steps], "trail": out.trail})
        except Stopped:
            pass
        except TurnError as e:
            events.put({"type": "error", "code": "unavailable", "detail": str(e)[:300]})
        except Exception as e:  # noqa: BLE001 - the stream must always end with an event
            events.put({"type": "error", "code": "internal", "detail": f"{type(e).__name__}: {e}"[:300]})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True, name="agent-run").start()

    async def stream():
        # An async generator is cancelled the moment the client disconnects, so `finally` runs at once and the
        # model call is told to stop (a sync generator would only be closed when it is next collected).
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    ev = await loop.run_in_executor(None, lambda: events.get(timeout=PING_EVERY))
                except queue.Empty:
                    # A model that is thinking sends nothing for a long while. A ping lets the caller notice a
                    # cancel and lets this server notice a closed connection, so neither waits for the model.
                    yield _sse({"type": "ping"})
                    continue
                if ev is None:
                    return
                yield _sse(ev)
        finally:
            stop.set()  # the client went away (or the run ended): stop spending model calls

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


PING_EVERY = 5.0  # seconds of silence before a ping


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"
