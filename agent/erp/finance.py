"""Finance tools for the ERP agent (read-only): statements, cash, receivables/payables, top parties.

Written in the style of `agent/tools/*.py`. It reads an ERPNext/Frappe database through a SELECT-only
MariaDB user (FIN_DB_* environment); nothing here can change data.

SQL safety: every value that comes from a model or user (company, dates, party, status, limits) is a bound
parameter. The only text joined into SQL is a fixed table/column name from the INVOICE map, chosen by an
enum-validated argument, and runs of `%s` placeholders for IN (...) lists.

Conventions that matter for correctness
* Amounts come from `tabGL Entry` (company currency) with is_cancelled = 0, so they match what ERPNext's
  own reports show. Invoices are read only for aging and listings.
* Profit & loss excludes Period Closing Vouchers (they only move profit into equity). The balance sheet
  includes them, and adds "profit_not_yet_closed" so Assets = Liabilities + Equity + that figure.
* Aging uses each invoice's *current* outstanding amount, aged against the due date. `as_of` sets the
  reference date for ageing, it does not rebuild historical outstanding.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import os
from typing import Any

from ..tool import Args, Def, Server, ToolError, P, choice, integer, string

CASH_ACCOUNT_TYPES = ("Bank", "Cash")
# Fixed identifiers for the two invoice kinds (never built from model input).
INVOICE = {
    "sales": dict(table="`tabSales Invoice`", party="customer", party_name="customer_name", label="Customer"),
    "purchase": dict(table="`tabPurchase Invoice`", party="supplier", party_name="supplier_name", label="Supplier"),
}


def _marks(n: int) -> str:
    return ",".join(["%s"] * n)


# --------------------------------------------------------------------------- connection


@dataclass(frozen=True)
class FinanceDB:
    host: str
    port: int
    user: str
    password: str
    name: str

    @staticmethod
    def from_env() -> "FinanceDB":
        """FIN_DB_HOST/PORT/USER/PASSWORD/NAME. The user should hold SELECT on that one database only."""
        name, password = os.environ.get("FIN_DB_NAME", ""), os.environ.get("FIN_DB_PASSWORD", "")
        if not name or not password:
            raise ToolError("The finance database is not configured (FIN_DB_NAME and FIN_DB_PASSWORD are not set).")
        return FinanceDB(
            os.environ.get("FIN_DB_HOST", "127.0.0.1"),
            int(os.environ.get("FIN_DB_PORT", "3306")),
            os.environ.get("FIN_DB_USER", "fin_ro"),
            password,
            name,
        )


def connect(cfg: FinanceDB):
    """A read-only, time-limited connection. Defence in depth: the DB user is SELECT-only as well."""
    import pymysql
    from pymysql.cursors import DictCursor

    conn = pymysql.connect(
        host=cfg.host, port=cfg.port, user=cfg.user, password=cfg.password, database=cfg.name,
        charset="utf8mb4", cursorclass=DictCursor, connect_timeout=5, read_timeout=20, autocommit=True,
    )
    with conn.cursor() as cur:
        cur.execute("SET SESSION TRANSACTION READ ONLY")
        cur.execute("SET SESSION max_statement_time = 15")
    return conn


# --------------------------------------------------------------------------- helpers


def _money(x: Any) -> float:
    return round(float(x or 0), 2)


def _date(a: Args, key: str, default: date) -> date:
    raw = a.str(key)
    if not raw:
        return default
    try:
        return date.fromisoformat(raw)
    except ValueError:
        raise ToolError(f"'{key}' must be a date like 2026-11-30, not '{raw}'.") from None


def _company(cur, a: Args) -> tuple[str, str]:
    """(company name, currency). Optional when the site has exactly one company."""
    cur.execute("SELECT name, default_currency FROM tabCompany ORDER BY name")
    rows = cur.fetchall()
    names = [r["name"] for r in rows]
    want = a.str("company")
    if not want:
        if len(rows) == 1:
            return rows[0]["name"], rows[0]["default_currency"]
        raise ToolError("Which company? Choose one of: " + ", ".join(names))
    for r in rows:
        if r["name"].lower() == want.lower():
            return r["name"], r["default_currency"]
    raise ToolError("No company called '" + want + "'. Choose one of: " + ", ".join(names))


def _fiscal_year_start(cur, on: date) -> date:
    cur.execute("SELECT MAX(year_start_date) d FROM `tabFiscal Year` WHERE year_start_date <= %s AND year_end_date >= %s", (on, on))
    row = cur.fetchone()
    return row["d"] if row and row["d"] else date(on.year, 1, 1)


def _ledger(cur, company: str, root_types: tuple[str, ...], start: date | None, end: date, *, closing: bool) -> list[dict]:
    """Per-account debit/credit totals of non-cancelled GL entries, for the given root types."""
    sql = (
        "SELECT a.root_type, a.name AS account, SUM(g.debit) AS debit, SUM(g.credit) AS credit "
        "FROM `tabGL Entry` g JOIN tabAccount a ON a.name = g.account "
        "WHERE g.company = %s AND g.is_cancelled = 0 AND g.posting_date <= %s AND a.root_type IN (" + _marks(len(root_types)) + ")"
    )
    args: list[Any] = [company, end, *root_types]
    if start is not None:
        sql += " AND g.posting_date >= %s"
        args.append(start)
    if not closing:
        sql += " AND g.voucher_type <> 'Period Closing Voucher'"
    sql += " GROUP BY a.root_type, a.name"
    cur.execute(sql, args)
    return cur.fetchall()


def _top(rows: list[dict], sign: int, n: int) -> list[dict]:
    """The n largest accounts by balance; sign +1 = debit-credit, -1 = credit-debit."""
    out = [{"account": r["account"], "amount": _money(sign * ((r["debit"] or 0) - (r["credit"] or 0)))} for r in rows]
    out = [r for r in out if abs(r["amount"]) >= 0.005]
    return sorted(out, key=lambda r: -abs(r["amount"]))[:n]


def _sum(rows: list[dict], sign: int) -> float:
    return _money(sum(sign * ((r["debit"] or 0) - (r["credit"] or 0)) for r in rows))


# --------------------------------------------------------------------------- the server


def finance(cfg: FinanceDB | None = None) -> Server:
    def run(fn):
        conn = connect(cfg or FinanceDB.from_env())
        try:
            with conn.cursor() as cur:
                return fn(cur)
        finally:
            conn.close()

    def list_companies(a: Args):
        def go(cur):
            cur.execute("SELECT name, default_currency AS currency, country, chart_of_accounts FROM tabCompany ORDER BY name")
            return cur.fetchall()
        return run(go)

    def profit_and_loss(a: Args):
        def go(cur):
            company, cur_code = _company(cur, a)
            end = _date(a, "to_date", date.today())
            start = _date(a, "from_date", _fiscal_year_start(cur, end))
            rows = _ledger(cur, company, ("Income", "Expense"), start, end, closing=False)
            inc = [r for r in rows if r["root_type"] == "Income"]
            exp = [r for r in rows if r["root_type"] == "Expense"]
            n = a.int("top", 8)
            income, expense = _sum(inc, -1), _sum(exp, +1)
            return {
                "company": company, "currency": cur_code, "from": str(start), "to": str(end),
                "income": income, "expenses": expense, "net_profit": _money(income - expense),
                "margin_pct": round((income - expense) / income * 100, 1) if income else None,
                "top_income_accounts": _top(inc, -1, n), "top_expense_accounts": _top(exp, +1, n),
            }
        return run(go)

    def balance_sheet(a: Args):
        def go(cur):
            company, cur_code = _company(cur, a)
            end = _date(a, "as_of", date.today())
            n = a.int("top", 6)
            bs = _ledger(cur, company, ("Asset", "Liability", "Equity"), None, end, closing=True)
            pl = _ledger(cur, company, ("Income", "Expense"), None, end, closing=True)
            assets = [r for r in bs if r["root_type"] == "Asset"]
            liab = [r for r in bs if r["root_type"] == "Liability"]
            eq = [r for r in bs if r["root_type"] == "Equity"]
            total_assets, total_liab, total_eq = _sum(assets, +1), _sum(liab, -1), _sum(eq, -1)
            unclosed = _sum(pl, -1)  # income - expense that no Period Closing Voucher has moved into equity yet
            return {
                "company": company, "currency": cur_code, "as_of": str(end),
                "assets": total_assets, "liabilities": total_liab, "equity": total_eq,
                "profit_not_yet_closed": unclosed,
                "check_assets_minus_liabilities_equity_profit": _money(total_assets - total_liab - total_eq - unclosed),
                "top_assets": _top(assets, +1, n), "top_liabilities": _top(liab, -1, n), "top_equity": _top(eq, -1, n),
            }
        return run(go)

    def trial_balance(a: Args):
        def go(cur):
            company, cur_code = _company(cur, a)
            end = _date(a, "to_date", date.today())
            rows = _ledger(cur, company, ("Asset", "Liability", "Equity", "Income", "Expense"), None, end, closing=True)
            by_root: dict[str, dict] = {}
            for r in rows:
                t = by_root.setdefault(r["root_type"], {"debit": 0.0, "credit": 0.0})
                t["debit"] += float(r["debit"] or 0)
                t["credit"] += float(r["credit"] or 0)
            total_d = sum(t["debit"] for t in by_root.values())
            total_c = sum(t["credit"] for t in by_root.values())
            return {
                "company": company, "currency": cur_code, "to": str(end),
                "by_root_type": {k: {"debit": _money(v["debit"]), "credit": _money(v["credit"])} for k, v in sorted(by_root.items())},
                "total_debit": _money(total_d), "total_credit": _money(total_c), "balanced": abs(total_d - total_c) < 0.01,
            }
        return run(go)

    def cash_position(a: Args):
        def go(cur):
            company, cur_code = _company(cur, a)
            end = _date(a, "as_of", date.today())
            cur.execute(
                "SELECT a.name AS account, a.account_type, SUM(g.debit) - SUM(g.credit) AS balance "
                "FROM `tabGL Entry` g JOIN tabAccount a ON a.name = g.account "
                "WHERE g.company = %s AND g.is_cancelled = 0 AND a.is_group = 0 AND g.posting_date <= %s "
                "AND a.account_type IN (" + _marks(len(CASH_ACCOUNT_TYPES)) + ") GROUP BY a.name, a.account_type",
                [company, end, *CASH_ACCOUNT_TYPES],
            )
            rows = [{"account": r["account"], "type": r["account_type"], "balance": _money(r["balance"])} for r in cur.fetchall()]
            rows = sorted((r for r in rows if abs(r["balance"]) >= 0.005), key=lambda r: -abs(r["balance"]))
            return {"company": company, "currency": cur_code, "as_of": str(end), "total": _money(sum(r["balance"] for r in rows)), "accounts": rows}
        return run(go)

    def aging(a: Args):
        spec = INVOICE["sales" if a.str("kind") == "receivable" else "purchase"]

        def go(cur):
            company, cur_code = _company(cur, a)
            ref = _date(a, "as_of", date.today())
            cur.execute(
                "SELECT " + spec["party"] + " AS party, " + spec["party_name"] + " AS party_name, posting_date, due_date, "
                "outstanding_amount * conversion_rate AS outstanding FROM " + spec["table"] +
                " WHERE company = %s AND docstatus = 1 AND outstanding_amount <> 0 AND posting_date <= %s",
                (company, ref),
            )
            buckets = {"not_due": 0.0, "1-30": 0.0, "31-60": 0.0, "61-90": 0.0, "90+": 0.0}
            parties: dict[str, dict] = {}
            for r in cur.fetchall():
                days = (ref - (r["due_date"] or r["posting_date"])).days
                key = "not_due" if days <= 0 else "1-30" if days <= 30 else "31-60" if days <= 60 else "61-90" if days <= 90 else "90+"
                amount = float(r["outstanding"] or 0)
                buckets[key] += amount
                p = parties.setdefault(r["party"], {"name": r["party_name"] or r["party"], "outstanding": 0.0, "invoices": 0, "oldest_days_overdue": 0})
                p["outstanding"] += amount
                p["invoices"] += 1
                p["oldest_days_overdue"] = max(p["oldest_days_overdue"], days)
            top = sorted(parties.values(), key=lambda p: -abs(p["outstanding"]))[: a.int("top", 8)]
            total = sum(buckets.values())
            overdue = total - buckets["not_due"]
            return {
                "company": company, "currency": cur_code, "kind": a.str("kind"), "as_of": str(ref),
                "total_outstanding": _money(total), "overdue": _money(overdue),
                "overdue_pct": round(overdue / total * 100, 1) if total else None,
                "buckets_days_past_due": {k: _money(v) for k, v in buckets.items()},
                "parties_with_balance": len(parties),
                "top_" + spec["label"].lower() + "s": [{**p, "outstanding": _money(p["outstanding"])} for p in top],
                "note": "Uses each invoice's current outstanding amount; as_of only sets the ageing date.",
            }
        return run(go)

    def top_parties(a: Args):
        spec = INVOICE["sales" if a.str("party") == "customer" else "purchase"]

        def go(cur):
            company, cur_code = _company(cur, a)
            end = _date(a, "to_date", date.today())
            start = _date(a, "from_date", _fiscal_year_start(cur, end))
            cur.execute(
                "SELECT " + spec["party"] + " AS party, MAX(" + spec["party_name"] + ") AS name, COUNT(*) AS invoices, "
                "SUM(base_grand_total) AS total, SUM(outstanding_amount * conversion_rate) AS outstanding FROM " + spec["table"] +
                " WHERE company = %s AND docstatus = 1 AND is_return = 0 AND posting_date BETWEEN %s AND %s "
                "GROUP BY party ORDER BY total DESC LIMIT %s",
                (company, start, end, a.int("limit", 10)),
            )
            rows = [{"party": r["party"], "name": r["name"], "invoices": r["invoices"], "total": _money(r["total"]), "outstanding": _money(r["outstanding"])} for r in cur.fetchall()]
            return {"company": company, "currency": cur_code, "from": str(start), "to": str(end), "party_type": spec["label"], "rows": rows}
        return run(go)

    def find_invoices(a: Args):
        spec = INVOICE[a.str("kind")]

        def go(cur):
            company, cur_code = _company(cur, a)
            sql = (
                "SELECT name, " + spec["party_name"] + " AS party, posting_date, due_date, base_grand_total AS total, "
                "outstanding_amount * conversion_rate AS outstanding, status FROM " + spec["table"] + " WHERE company = %s AND docstatus = 1"
            )
            args: list[Any] = [company]
            if a.has("party"):
                sql += " AND (" + spec["party"] + " LIKE %s OR " + spec["party_name"] + " LIKE %s)"
                args += ["%" + a.str("party") + "%"] * 2
            if a.has("status"):
                sql += " AND status = %s"
                args.append(a.str("status"))
            sql += " ORDER BY posting_date DESC, name DESC LIMIT %s"
            args.append(a.int("limit", 10))
            cur.execute(sql, args)
            rows = [{"invoice": r["name"], "party": r["party"], "date": str(r["posting_date"]), "due": str(r["due_date"]), "total": _money(r["total"]), "outstanding": _money(r["outstanding"]), "status": r["status"]} for r in cur.fetchall()]
            return {"company": company, "currency": cur_code, "count": len(rows), "invoices": rows}
        return run(go)

    company = P("company", string().describe("Company name from list_companies. Optional when there is only one.").opt())
    date_to = P("to_date", string().describe("End date, YYYY-MM-DD. Default today.").opt())
    as_of = P("as_of", string().describe("Date, YYYY-MM-DD. Default today.").opt())
    date_from = P("from_date", string().describe("Start date, YYYY-MM-DD. Default: start of the fiscal year.").opt())

    def top(default: int) -> P:
        return P("top", integer().at_least(1).at_most(25).describe("How many accounts to list (default " + str(default) + ").").opt())

    return Server(
        name="erp-finance",
        instructions="Read-only finance tools over an ERPNext database: statements from the general ledger, cash, receivables and payables ageing, top customers/suppliers and invoice lookup.",
        tools=(
            Def("list_companies", "The companies in this ERP with their currency. Call first when the user does not name a company.", list_companies),
            Def("profit_and_loss", "Income, expenses and net profit for a period (default: this fiscal year to date), with the biggest income and expense accounts.", profit_and_loss,
                input=(company, date_from, date_to, top(8))),
            Def("balance_sheet", "Assets, liabilities and equity at a date, the profit not yet closed into equity, a self-check that the sheet balances, and the biggest accounts of each.", balance_sheet,
                input=(company, as_of, top(6))),
            Def("trial_balance", "Total debits and credits by account type up to a date, and whether the ledger balances.", trial_balance, input=(company, date_to)),
            Def("cash_position", "Balances of all bank and cash accounts at a date, with the total.", cash_position, input=(company, as_of)),
            Def("aging", "Receivables (what customers owe) or payables (what we owe suppliers): total, overdue amount, ageing buckets and the biggest parties.", aging,
                input=(P("kind", choice("receivable", "payable").describe("receivable = customers owe us; payable = we owe suppliers")), company, as_of, top(8))),
            Def("top_parties", "Customers by sales, or suppliers by purchases, over a period (default: this fiscal year), with what each still owes or is owed.", top_parties,
                input=(P("party", choice("customer", "supplier")), company, date_from, date_to, P("limit", integer().at_least(1).at_most(25).opt()))),
            Def("find_invoices", "Recent submitted sales or purchase invoices, optionally for one party or status.", find_invoices,
                input=(P("kind", choice("sales", "purchase")), company, P("party", string().describe("Part of the customer/supplier name or id.").opt()),
                       P("status", choice("Paid", "Unpaid", "Overdue", "Partly Paid").opt()), P("limit", integer().at_least(1).at_most(25).opt()))),
        ),
    )
