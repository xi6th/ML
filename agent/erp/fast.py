"""Questions a tool answers outright: run the tool and word the result in code, with no model turn.

On a CPU model every turn costs minutes of thinking. For a plain "sales this month" or "profit and loss for each
company" the tool already returns the whole answer, so a model turn would only restate it. `fast_answer` returns
None for anything it is not sure about, and the normal model-driven specialists take over.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Callable

from .modules import PERIODS, period_dates

# Words that mean the question is about something finer than the plain summary: leave those to the model.
_COMPLEX = re.compile(
    r"\b(order|orders|quotation|quote|customer|customers|supplier|item|items|product|products|by|top|compare|versus|vs|trend|why|"
    r"forecast|budget|target|margin|per|each item|deliver|delivery|pipeline|invoice|invoices|receivable|payable)\b", re.I)
_SALES = re.compile(r"\b(sales|turnover|sold)\b", re.I)
_PNL = re.compile(r"\b(profit|loss|p\s*&\s*l|p\s+and\s+l|profit and loss)\b", re.I)
_PERIOD_WORDS = (
    (r"\btoday\b", "today"), (r"\blast month\b", "last_month"), (r"\bthis month\b|\bmonth to date\b|\bmtd\b", "this_month"),
    (r"\bthis quarter\b", "this_quarter"), (r"\bthis year\b|\bytd\b|\byear to date\b", "this_year"),
    (r"\blast 30 days\b|\bpast 30 days\b", "last_30_days"),
)

Call = Callable[[str, dict], tuple[bool, str]]  # (tool name, args) -> (ok, text)


def _period(task: str) -> str | None:
    for pat, name in _PERIOD_WORDS:
        if re.search(pat, task, re.I):
            return name
    return None


def _money(v, cur: str) -> str:
    try:
        return f"{cur} {float(v):,.0f}"
    except (TypeError, ValueError):
        return f"{cur} 0"


def _company_filter(task: str, names: list[str]) -> list[str]:
    low = task.lower()
    hit = [n for n in names if n.lower() in low]
    return hit or names


def fast_answer(task: str, call: Call, today: date | None = None) -> tuple[str, str] | None:
    """(agent id, markdown reply) when the question is a plain sales or profit-and-loss question, else None."""
    task = (task or "").strip()
    if not task or len(task) > 200:
        return None
    today = today or date.today()
    if _SALES.search(task) and not _PNL.search(task) and not _COMPLEX.search(task):
        period = _period(task) or "this_month"
        ok, text = call("selling__sales_summary", {"period": period})
        if not ok:
            return None
        return "selling", _sales_reply(json.loads(text), period)
    if _PNL.search(task) and not _SALES.search(task) and not _COMPLEX.search(task.replace("profit and loss", "")):
        period = _period(task) or "this_month"
        start, end = period_dates(period, today)
        ok, text = call("accounts__list_companies", {})
        if not ok:
            return None
        names = [c["name"] for c in json.loads(text)]
        rows, quiet = [], []
        for name in _company_filter(task, names):
            ok, text = call("accounts__profit_and_loss", {"company": name, "from_date": str(start), "to_date": str(end)})
            if not ok:
                return None
            d = json.loads(text)
            (rows if (d.get("income") or d.get("expenses")) else quiet).append(d)
        return "accounts", _pnl_reply(rows, quiet, period, start, end)
    return None


def _label(period: str) -> str:
    return period.replace("_", " ")


def _sales_reply(d: dict, period: str) -> str:
    rows = d.get("companies") or []
    head = f"**Sales, {_label(period)}** ({d.get('from')} to {d.get('to')})"
    if not rows:
        return head + "\n\nNo sales invoices were posted in this period."
    lines = [head, "", "| Company | Invoices | Net sales | Returns | Orders booked |", "|---|---:|---:|---:|---:|"]
    for r in rows:
        cur = r.get("currency", "")
        lines.append(f"| {r['company']} | {int(r.get('invoices') or 0)} | {_money(r.get('net_sales'), cur)} | "
                     f"{_money(r.get('returns'), cur)} | {int(r.get('orders_booked') or 0)} ({_money(r.get('orders_value'), cur)}) |")
    quiet = d.get("no_activity_in_period") or []
    if quiet:
        lines += ["", "No activity: " + ", ".join(quiet) + "."]
    lines += ["", "Net of tax; returns are credit notes."]
    return "\n".join(lines)


def _pnl_reply(rows: list[dict], quiet: list[dict], period: str, start: date, end: date) -> str:
    head = f"**Profit and loss, {_label(period)}** ({start} to {end})"
    if not rows:
        return head + "\n\nNo income or expenses were posted in this period."
    lines = [head, "", "| Company | Income | Expenses | Net profit | Margin |", "|---|---:|---:|---:|---:|"]
    for d in rows:
        cur = d.get("currency", "")
        m = d.get("margin_pct")
        lines.append(f"| {d['company']} | {_money(d.get('income'), cur)} | {_money(d.get('expenses'), cur)} | "
                     f"{_money(d.get('net_profit'), cur)} | {'' if m is None else f'{m}%'} |")
    if quiet:
        lines += ["", "No activity: " + ", ".join(d["company"] for d in quiet) + "."]
    return "\n".join(lines)
