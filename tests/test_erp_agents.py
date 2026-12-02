"""Tests for the ERP agents (AGENT_PROFILE=erp): profile switch, read-only tools, routing and pre-routing.

No database or model is needed except for the last block, which runs only when FIN_DB_NAME and
FIN_DB_PASSWORD are set (a restored ERPNext database and a SELECT-only user).
"""
import json
import os
import re

import pytest

from agent.erp import modules as erp_modules
from agent.erp.orchestrator import dispatch, plan
from agent.prompts import system_prompt
from agent.runtime import Callbacks, agent_ids, run_agent
from agent.tools import Context, registry
from agent.types import TurnResult

MODULE_IDS = ["accounts", "selling", "buying", "stock", "hr", "projects", "crm", "assets", "manufacturing"]


class Script:
    """A fake model: returns the prepared turns in order and records what it was shown."""

    def __init__(self, *turns):
        self.turns, self.seen = list(turns), []

    def __call__(self, messages, tools, on_delta):
        self.seen.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools]})
        t = self.turns.pop(0)
        if on_delta and t.content and not t.tool_calls:
            on_delta(t.content)
        return t


def say(text):
    return TurnResult(200, text)


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "proj").mkdir()
    return Context((tmp_path / "proj").resolve(), (tmp_path / "state").resolve())


@pytest.fixture
def erp_profile(monkeypatch):
    monkeypatch.setenv("AGENT_PROFILE", "erp")
    monkeypatch.delenv("AGENT_PREROUTE", raising=False)


# --------------------------------------------------------------------------- profile


def test_the_default_profile_is_unchanged(monkeypatch):
    monkeypatch.delenv("AGENT_PROFILE", raising=False)
    assert agent_ids() == ["concierge", "runs", "data", "code"]


def test_the_erp_profile_has_one_agent_per_module(erp_profile):
    assert agent_ids() == ["concierge", *MODULE_IDS]


def test_an_unknown_profile_is_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_PROFILE", "crm")
    with pytest.raises(ValueError, match="AGENT_PROFILE"):
        agent_ids()


def test_the_erp_prompt_does_not_claim_to_be_the_ml_project(erp_profile):
    text = system_prompt("Selling, the sales agent", today="2026-01-01")
    assert "ERP assistant" in text and "Machine Learning project" not in text and "training code" not in text


def test_an_erp_specialist_sees_only_its_own_tools_and_the_shared_memory(erp_profile, ctx):
    model = Script(say("ok"))
    run_agent(model, [{"role": "user", "content": "hi"}], agent="stock", ctx=ctx)
    tools = set(model.seen[0]["tools"])
    assert {"stock__stock_value_by_warehouse", "memory__remember"} <= tools
    assert not any(t.startswith(("accounts__", "selling__", "project__", "runs__")) for t in tools)


# --------------------------------------------------------------------------- tools are read-only and constant SQL


def test_every_erp_tool_is_read_only_and_has_a_valid_schema(erp_profile, ctx):
    servers = registry(ctx)
    assert set(servers) == {*MODULE_IDS, "memory"}
    for module in MODULE_IDS:
        for d in servers[module].tools:
            assert not d.write and not d.destructive, module + "." + d.name
            schema = d.schema()
            assert schema["type"] == "object"
            assert set(schema.get("required", [])) <= set(schema["properties"])
            json.dumps(schema)


ALL_REPORTS = [
    r for tup in (erp_modules.SELLING, erp_modules.BUYING, erp_modules.STOCK, erp_modules.HR, erp_modules.PROJECTS,
                  erp_modules.CRM, erp_modules.ASSETS, erp_modules.MANUFACTURING) for r in tup
]


@pytest.mark.parametrize("report", ALL_REPORTS, ids=lambda r: r.name)
def test_report_sql_is_a_constant_company_scoped_select(report):
    sql = report.sql
    assert sql.lstrip().upper().startswith("SELECT") and ";" not in sql
    assert not re.search(r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|GRANT|TRUNCATE|REPLACE)\b", sql, re.I)
    named = set(re.findall(r"%\((\w+)\)s", sql))
    assert "company" in named, "every report is scoped to one company"
    assert named <= set(report.uses) <= {"company", "from_date", "to_date", "limit"}
    assert not re.search(r"%s", sql), "values are bound by name, never positional or formatted in"


def test_payroll_is_aggregate_only():
    sql = next(r.sql for r in erp_modules.HR if r.name == "payroll_by_month")
    assert "GROUP BY" in sql and not re.search(r"\b(employee|employee_name)\b", sql, re.I)


# --------------------------------------------------------------------------- routing


@pytest.mark.parametrize("task,want", [
    ("What's our profit this year?", {"accounts"}),
    ("Who owes us money and how overdue is it?", {"accounts"}),
    ("List open sales orders still to deliver", {"selling"}),
    ("Which purchase orders are waiting to be received?", {"buying"}),
    ("Stock value by warehouse", {"stock"}),
    ("How many employees do we have per department?", {"hr"}),
    ("What was payroll last month?", {"hr"}),
    ("Which tasks are overdue?", {"projects"}),
    ("Show the lead funnel", {"crm"}),
    ("What is the book value of our fixed assets?", {"assets"}),
    ("Work orders in progress and active BOMs", {"manufacturing"}),
    ("Give me a business overview: cash, open sales orders and stock value", {"accounts", "selling", "stock"}),
    ("Compare payroll to revenue this quarter", {"hr", "accounts"}),
    ("Which companies are in the system?", {"accounts"}),
    ("list all the companies", {"accounts"}),
])
def test_tasks_are_assigned_to_the_right_modules(task, want):
    assert {a.module for a in plan(task).assignments} == want


@pytest.mark.parametrize("task", ["Hello", "Draft an email to the board", "and for Demo UK?"])
def test_a_task_nothing_matches_falls_back(task):
    assert plan(task).fallback and not plan(task).assignments


def test_a_multi_module_request_tells_each_specialist_to_answer_only_its_part():
    reqs = {a.module: a.request for a in plan("How is cash and which sales orders are still open?").assignments}
    assert set(reqs) == {"accounts", "selling"}
    assert all("Answer only the part" in r for r in reqs.values())
    assert "Answer only the part" not in plan("Stock value by warehouse").assignments[0].request


def test_the_company_is_found_in_the_task():
    p = plan("Net profit for Demo UK", ["Demo 3", "Demo UK"])
    assert p.assignments[0].company == "Demo UK"
    assert plan("profit please", ["Demo 3", "Demo UK"]).assignments[0].company is None


def test_dispatch_isolates_a_failing_specialist():
    def runner(a):
        if a.module == "accounts":
            raise RuntimeError("db down")
        return "fine"

    rep = dispatch("How is cash and which sales orders are still open?", runner)
    by = {o.module: o for o in rep.outcomes}
    assert by["selling"].ok and not by["accounts"].ok and "db down" in by["accounts"].text


# --------------------------------------------------------------------------- pre-routing in run_agent


def ask(model, text, **kw):
    return run_agent(model, [{"role": "user", "content": text}], ctx=kw.pop("ctx"), today="2026-01-01", **kw)


def test_one_matched_module_answers_directly_with_no_merge_call(erp_profile, ctx):
    model = Script(say("3 orders are still open."))
    events = []
    out = ask(model, "Which sales orders are still open?", ctx=ctx,
              cb=Callbacks(on_agent=events.append))
    assert out.agent == "concierge" and out.trail == ["selling"]
    assert out.result.reply == "3 orders are still open."
    assert len(model.seen) == 1 and "Your role: Selling" in model.seen[0]["messages"][0]["content"]
    assert [s.label for s in out.result.steps] == ["Selling answered"] and events[0] == "concierge" and "selling" in events


def test_several_modules_are_merged_in_one_toolless_model_call(erp_profile, ctx):
    model = Script(say("Open orders: 4."), say("Cash: NGN 2.9bn."), say("Cash is NGN 2.9bn and 4 orders are open."))
    out = ask(model, "How is Demo 3 doing on cash, and which sales orders are still open?", ctx=ctx)
    assert out.trail == ["selling", "accounts"]
    assert out.result.reply == "Cash is NGN 2.9bn and 4 orders are open."
    merge = model.seen[2]
    assert merge["tools"] == [], "the merge turn offers no tools"
    prompt = merge["messages"][-1]["content"]
    assert "## Selling\nOpen orders: 4." in prompt and "## Accounts\nCash: NGN 2.9bn." in prompt
    assert [s.label for s in out.result.steps] == ["Selling answered", "Accounts answered"]


def test_a_failed_specialist_is_reported_and_still_merged(erp_profile, ctx):
    model = Script(TurnResult(500, detail="boom"), say("Sorry, Selling could not answer."))
    out = ask(model, "Which sales orders are still open?", ctx=ctx)
    assert out.result.reply == "Sorry, Selling could not answer."
    assert out.result.steps[0].ok is False and "could not answer" in out.result.steps[0].error
    assert "Selling could not answer" in model.seen[1]["messages"][-1]["content"]


def test_a_task_that_cannot_be_placed_goes_to_the_guide_model(erp_profile, ctx):
    model = Script(say("Which area do you mean?"))
    out = run_agent(
        model, [{"role": "user", "content": "How is cash?"}, {"role": "assistant", "content": "NGN 2.9bn."},
                {"role": "user", "content": "and for Demo UK?"}],
        ctx=ctx, today="2026-01-01",
    )
    assert out.result.reply == "Which area do you mean?" and out.trail == []
    assert {"ask_accounts", "ask_selling", "ask_manufacturing"} <= set(model.seen[0]["tools"])
    assert "Your role: Guide, who knows the whole ERP" in model.seen[0]["messages"][0]["content"]


def test_pre_routing_can_be_switched_off(erp_profile, ctx, monkeypatch):
    monkeypatch.setenv("AGENT_PREROUTE", "0")
    model = Script(say("hello"))
    out = ask(model, "Which sales orders are still open?", ctx=ctx)
    assert out.trail == [] and "ask_selling" in model.seen[0]["tools"]


def test_the_ml_profile_never_pre_routes(monkeypatch, ctx):
    monkeypatch.delenv("AGENT_PROFILE", raising=False)
    model = Script(say("hi"))
    out = ask(model, "Which sales orders are still open?", ctx=ctx)
    assert out.trail == [] and "ask_runs" in model.seen[0]["tools"]


def test_agent_endpoints_require_the_bearer_token_when_one_is_set(erp_profile, ctx, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agent import router as router_module

    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(ctx.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(ctx.state_dir))
    model = Script(say("ok"))
    monkeypatch.setattr(router_module, "ChatClient", lambda: type("C", (), {"turn": staticmethod(model)})())
    app = FastAPI()
    app.include_router(router_module.router)
    client = TestClient(app)
    body = {"messages": [{"role": "user", "content": "Which sales orders are still open?"}]}

    assert client.get("/agent/agents").status_code == 200, "open when no token is configured"
    monkeypatch.setenv("AGENT_API_TOKEN", "s3cret-token")
    assert client.get("/agent/agents").status_code == 401
    assert client.post("/agent", json=body).status_code == 401
    assert client.post("/agent", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/agent/agents", headers={"Authorization": "Bearer s3cret-token"}).status_code == 200
    ok = client.post("/agent", json=body, headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 200 and '"type": "done"' in ok.text
    assert len(model.seen if hasattr(model, "seen") else []) == 1, "unauthorised calls never reached the model"


def test_post_agent_lists_the_erp_agents_and_streams_a_routed_answer(erp_profile, ctx, monkeypatch):
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from agent import router as router_module

    monkeypatch.setenv("AGENT_PROJECT_ROOT", str(ctx.root))
    monkeypatch.setenv("AGENT_STATE_DIR", str(ctx.state_dir))
    model = Script(say("4 orders are open."))
    monkeypatch.setattr(router_module, "ChatClient", lambda: type("C", (), {"turn": staticmethod(model)})())
    app = FastAPI()
    app.include_router(router_module.router)
    client = TestClient(app)

    assert [a["id"] for a in client.get("/agent/agents").json()] == ["concierge", *MODULE_IDS]
    resp = client.post("/agent", json={"messages": [{"role": "user", "content": "Which sales orders are still open?"}]})
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    done = events[-1]
    assert done["type"] == "done" and done["reply"] == "4 orders are open." and done["trail"] == ["selling"]
    assert any(e["type"] == "agent" and e["id"] == "selling" for e in events)
    assert client.post("/agent", json={"agent": "runs", "messages": [{"role": "user", "content": "hi"}]}).status_code == 400


# --------------------------------------------------------------------------- against a real database (optional)

DB = pytest.mark.skipif(not (os.environ.get("FIN_DB_NAME") and os.environ.get("FIN_DB_PASSWORD")), reason="FIN_DB_NAME / FIN_DB_PASSWORD not set")


@DB
def test_every_tool_runs_and_the_books_balance(erp_profile, ctx):
    servers = registry(ctx)
    companies = json.loads(servers["accounts"].find("list_companies").call({}).text)
    assert companies
    for c in companies:
        tb = json.loads(servers["accounts"].find("trial_balance").call({"company": c["name"]}).text)
        bs = json.loads(servers["accounts"].find("balance_sheet").call({"company": c["name"]}).text)
        assert tb["balanced"], c["name"]
        assert abs(bs["check_assets_minus_liabilities_equity_profit"]) < 0.01, c["name"]
    for m in MODULE_IDS[1:]:
        for d in servers[m].tools:
            res = d.call({"company": companies[0]["name"]})
            assert not res.is_error, f"{m}.{d.name}: {res.text[:120]}"


@DB
def test_a_specialist_loop_calls_a_real_module_tool_and_uses_its_result(erp_profile, ctx):
    from agent.types import ToolCall

    args = json.dumps({"company": json.loads(registry(ctx)["accounts"].find("list_companies").call({}).text)[0]["name"], "limit": 2})
    model = Script(TurnResult(200, "", [ToolCall("c1", "selling__open_orders", args)]), say("Done."))
    out = run_agent(model, [{"role": "user", "content": "hi"}], agent="selling", ctx=ctx, today="2026-01-01")
    tool_msg = next(m for m in model.seen[1]["messages"] if m["role"] == "tool")
    assert out.result.reply == "Done." and '"report": "open_orders"' in tool_msg["content"] and '"rows"' in tool_msg["content"]


@DB
def test_the_database_connection_refuses_writes():
    from agent.erp.finance import FinanceDB, connect

    conn = connect(FinanceDB.from_env())
    try:
        with conn.cursor() as cur:
            with pytest.raises(Exception):
                cur.execute("UPDATE `tabCompany` SET abbr = abbr")
    finally:
        conn.close()


@DB
def test_company_names_are_validated_not_injected(erp_profile, ctx):
    res = registry(ctx)["accounts"].find("profit_and_loss").call({"company": "x' OR '1'='1"})
    assert res.is_error and "No company called" in res.text


def test_sales_summary_periods_and_default_tool_set():
    from datetime import date

    from agent.erp.modules import period_dates

    d = date(2026, 12, 2)
    assert period_dates("this_month", d) == (date(2026, 12, 1), d)
    assert period_dates("last_month", d) == (date(2026, 11, 1), date(2026, 11, 30))
    assert period_dates("last_month", date(2026, 1, 15)) == (date(2025, 12, 1), date(2025, 12, 31))
    assert period_dates("this_quarter", d) == (date(2026, 10, 1), d)
    with pytest.raises(Exception):
        period_dates("someday", d)
    from agent.erp.modules import module_by_id

    names = [t.name for t in module_by_id("selling").build(None).tools]
    assert names[0] == "sales_summary" and "orders_by_status" in names


def test_fast_answer_plain_sales_and_pnl_only():
    import json
    from datetime import date
    from agent.erp.fast import fast_answer

    seen = []

    def call(name, args):
        seen.append((name, args))
        if name == "selling__sales_summary":
            return True, json.dumps({"from": "2026-12-01", "to": "2026-12-02", "companies": [
                {"company": "Demo 3", "currency": "NGN", "invoices": 2, "net_sales": 1000, "returns": 0, "orders_booked": 1, "orders_value": 500}],
                "no_activity_in_period": ["Demo UK"]})
        if name == "accounts__list_companies":
            return True, json.dumps([{"name": "Demo 3"}, {"name": "Demo UK"}])
        d = {"company": args["company"], "currency": "NGN", "income": 900 if args["company"] == "Demo 3" else 0, "expenses": 400 if args["company"] == "Demo 3" else 0,
             "net_profit": 500, "margin_pct": 55.6}
        return True, json.dumps(d)

    agent, text = fast_answer("whats our sales for this month", call, date(2026, 12, 2))
    assert agent == "selling" and "Demo 3" in text and "NGN 1,000" in text and "Demo UK" in text
    agent, text = fast_answer("what was the profit and loss for each this month", call, date(2026, 12, 2))
    assert agent == "accounts" and "NGN 500" in text and "No activity: Demo UK" in text
    assert seen[-1][1]["from_date"] == "2026-12-01"
    assert fast_answer("sales by customer this month", call) is None
    assert fast_answer("why did profit drop", call) is None
    assert fast_answer("create a sales order", call) is None
