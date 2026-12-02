"""Agents for the Machine Learning project: a tool framework, an agent loop, specialist agents and an MCP server.

A port of the architecture of the Daymark app's agents (Go), sized for this project:

    tool.py      tools defined once: typed inputs, validation, JSON Schema, flags (write / destructive)
    tools/       the project's tools: project files, training runs, datasets, shared memory
    host.py      which tools an agent is offered (destructive ones never; read-only features only reads)
    loop.py      the agent loop: stream, call tools, repeat, with a call budget and a forced final answer
    client.py    a streaming client for any OpenAI-compatible endpoint (default: a local Ollama)
    services.py  the specialist agents and the guide that asks them
    runtime.py   run_agent(): pick the agent, build its prompt and tools, run the loop
    mcp.py       the same tools as stdio MCP servers (for Claude Code)
    router.py    POST /agent, streamed over Server-Sent Events (included by api.py when present)
    profile.py   AGENT_PROFILE: serve the project's own agents (ml, default) or the ERP's (erp)
    erp/         the ERP profile: a read-only specialist per ERPNext module (Accounts, Selling, Buying, Stock,
                 HR, Projects, CRM, Assets, Manufacturing) and a keyword router that assigns tasks to them

With AGENT_PROFILE=erp, runtime.py places each request by keyword first and runs only the matching specialists;
the guide model merges several answers (AGENT_PREROUTE=0 hands the choice to the guide model instead).

See `python -m agent` for the command line.
"""
