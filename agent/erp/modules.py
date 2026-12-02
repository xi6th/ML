"""One read-only specialist per ERPNext module, built from small declarative specs.

A module is a `ModuleSpec`: its id/label, the words that signal it (used by orchestrator.py), the role text
the model reads, and a tool server. Accounts reuses finance.py. Every other module is a list of canned
`Report`s, i.e. fixed, parameterised SELECTs, so a small model picks a report by name and never writes SQL.

Safety: SQL text here is constant. company / dates / limit are bound parameters; the company is validated
against tabCompany. Payroll is aggregate-only (no per-employee pay), and no tool returns contact details.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Callable

from .finance import FinanceDB, _company, _date, _fiscal_year_start, connect, finance

from ..tool import Args, Def, Server, P, ToolError, integer, string


# --------------------------------------------------------------------------- reports


@dataclass(frozen=True)
class Report:
    name: str
    description: str
    sql: str  # constant; named params from: company, from_date, to_date, limit
    uses: tuple[str, ...] = ("company",)
    overview: bool = False  # part of the module's no-model "overview"


def _clean(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        if isinstance(v, Decimal):
            v = round(float(v), 2)
        elif isinstance(v, (date,)):
            v = str(v)
        out[k] = v
    return out


def _report_def(module: str, rep: Report, cfg: FinanceDB | None) -> Def:
    def run(a: Args):
        conn = connect(cfg or FinanceDB.from_env())
        try:
            with conn.cursor() as cur:
                company, currency = _company(cur, a)
                end = _date(a, "to_date", date.today())
                params = {
                    "company": company,
                    "to_date": end,
                    "from_date": _date(a, "from_date", _fiscal_year_start(cur, end)),
                    "limit": a.int("limit", 10),
                }
                cur.execute(rep.sql, params)
                rows = [_clean(r) for r in cur.fetchall()]
                out: dict = {"module": module, "report": rep.name, "company": company, "currency": currency}
                if "from_date" in rep.uses:
                    out["from"], out["to"] = str(params["from_date"]), str(end)
                out["rows"] = rows
                return out
        finally:
            conn.close()

    inputs = [P("company", string().describe("Company name. Optional when there is only one.").opt())]
    if "from_date" in rep.uses:
        inputs.append(P("from_date", string().describe("Start date, YYYY-MM-DD. Default: start of the fiscal year.").opt()))
    if "to_date" in rep.uses:
        inputs.append(P("to_date", string().describe("End date, YYYY-MM-DD. Default today.").opt()))
    if "limit" in rep.uses:
        inputs.append(P("limit", integer().at_least(1).at_most(25).describe("Rows to return (default 10).").opt()))
    return Def(rep.name, rep.description, run, input=tuple(inputs))


def reports_server(module: str, label: str, reports: tuple[Report, ...], cfg: FinanceDB | None = None) -> Server:
    return Server(
        name="erp-" + module,
        instructions="Read-only " + label + " reports over an ERPNext database.",
        tools=tuple(_report_def(module, r, cfg) for r in reports),
    )


DATES = ("company", "from_date", "to_date")
DATES_LIMIT = ("company", "from_date", "to_date", "limit")
LIMIT = ("company", "limit")

SELLING = (
    Report("quotations_by_status", "Quotations in a period by status: count and value.",
           "SELECT status, COUNT(*) AS quotations, SUM(base_grand_total) AS value FROM tabQuotation "
           "WHERE company = %(company)s AND docstatus < 2 AND transaction_date BETWEEN %(from_date)s AND %(to_date)s "
           "GROUP BY status ORDER BY value DESC", DATES, True),
    Report("orders_by_status", "Sales orders in a period by status: count and value.",
           "SELECT status, COUNT(*) AS orders, SUM(base_grand_total) AS value FROM `tabSales Order` "
           "WHERE company = %(company)s AND docstatus < 2 AND transaction_date BETWEEN %(from_date)s AND %(to_date)s "
           "GROUP BY status ORDER BY value DESC", DATES, True),
    Report("open_orders", "Sales orders still to deliver and/or bill, soonest delivery first, with % delivered and % billed.",
           "SELECT name AS sales_order, customer, transaction_date AS date, delivery_date, base_grand_total AS value, "
           "per_delivered, per_billed, status FROM `tabSales Order` WHERE company = %(company)s AND docstatus = 1 "
           "AND status IN ('To Deliver and Bill', 'To Deliver', 'To Bill') ORDER BY delivery_date LIMIT %(limit)s", LIMIT),
)

# --------------------------------------------------------------------------- sales summary
# One call answers "what are our sales this month?": it defaults to the current month and, when no company is
# named, reports every company instead of failing with "Which company?" (which costs the model another turn).

PERIODS = ("today", "this_month", "last_month", "this_quarter", "this_year", "last_30_days")


def period_dates(name: str, today: date) -> tuple[date, date]:
    """(start, end) for a named period, ends included; a ToolError for an unknown name."""
    if name == "today":
        return today, today
    if name == "this_month":
        return today.replace(day=1), today
    if name == "last_month":
        end = today.replace(day=1) - timedelta(days=1)
        return end.replace(day=1), end
    if name == "this_quarter":
        return date(today.year, 3 * ((today.month - 1) // 3) + 1, 1), today
    if name == "this_year":
        return date(today.year, 1, 1), today
    if name == "last_30_days":
        return today - timedelta(days=29), today
    raise ToolError("'period' must be one of: " + ", ".join(PERIODS) + ".")


_SALES_SQL = (
    "SELECT COUNT(CASE WHEN is_return = 0 THEN 1 END) AS invoices, COUNT(CASE WHEN is_return = 1 THEN 1 END) AS credit_notes, "
    "COALESCE(SUM(CASE WHEN is_return = 0 THEN base_net_total END), 0) AS sales, "
    "COALESCE(SUM(CASE WHEN is_return = 1 THEN base_net_total END), 0) AS returns, "
    "COALESCE(SUM(base_net_total), 0) AS net_sales, COALESCE(SUM(base_grand_total), 0) AS total_incl_tax "
    "FROM `tabSales Invoice` WHERE company = %(company)s AND docstatus = 1 AND posting_date BETWEEN %(from_date)s AND %(to_date)s"
)
_ORDERS_SQL = (
    "SELECT COUNT(*) AS orders_booked, COALESCE(SUM(base_grand_total), 0) AS orders_value FROM `tabSales Order` "
    "WHERE company = %(company)s AND docstatus = 1 AND transaction_date BETWEEN %(from_date)s AND %(to_date)s"
)


def _sales_summary_def(cfg: FinanceDB | None) -> Def:
    def run(a: Args):
        today = date.today()
        if a.str("period"):
            start, end = period_dates(a.str("period").strip().lower().replace(" ", "_"), today)
        else:
            start, end = _date(a, "from_date", today.replace(day=1)), _date(a, "to_date", today)
        conn = connect(cfg or FinanceDB.from_env())
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT name, default_currency FROM tabCompany ORDER BY name")
                companies = cur.fetchall()
                want = a.str("company").strip().lower()
                if want:
                    companies = [c for c in companies if c["name"].lower() == want]
                    if not companies:
                        raise ToolError("No company with that name. Leave 'company' empty to see every company.")
                out = []
                for c in companies:
                    params = {"company": c["name"], "from_date": start, "to_date": end}
                    cur.execute(_SALES_SQL, params)
                    row = _clean(cur.fetchone() or {})
                    cur.execute(_ORDERS_SQL, params)
                    row.update(_clean(cur.fetchone() or {}))
                    out.append({"company": c["name"], "currency": c["default_currency"], **row})
                quiet = [r["company"] for r in out if not (r.get("invoices") or r.get("credit_notes") or r.get("orders_booked"))]
                out = [r for r in out if r["company"] not in quiet]  # keep the answer short for a small model
                return {
                    "report": "sales_summary", "from": str(start), "to": str(end), "companies": out,
                    "no_activity_in_period": quiet,
                    "note": "Sales are submitted Sales Invoices, net of tax; returns are credit notes; orders are submitted Sales Orders.",
                }
        finally:
            conn.close()

    return Def(
        "sales_summary",
        "Sales invoiced in a period: invoices, sales, returns, net sales and total with tax, plus orders booked, per company. "
        "Defaults to this month and to every company: call it with no arguments for 'our sales this month'.",
        run,
        input=(
            P("period", string().describe("One of: " + ", ".join(PERIODS) + ". Default this_month.").opt()),
            P("company", string().describe("One company. Leave empty for every company.").opt()),
            P("from_date", string().describe("Start date YYYY-MM-DD (instead of period).").opt()),
            P("to_date", string().describe("End date YYYY-MM-DD (instead of period).").opt()),
        ),
    )


def _selling_server(cfg: FinanceDB | None) -> Server:
    base = reports_server("selling", "Selling", SELLING, cfg)
    return Server(name=base.name, instructions=base.instructions, tools=(_sales_summary_def(cfg), *base.tools))

BUYING = (
    Report("purchase_orders_by_status", "Purchase orders in a period by status: count and value.",
           "SELECT status, COUNT(*) AS orders, SUM(base_grand_total) AS value FROM `tabPurchase Order` "
           "WHERE company = %(company)s AND docstatus < 2 AND transaction_date BETWEEN %(from_date)s AND %(to_date)s "
           "GROUP BY status ORDER BY value DESC", DATES, True),
    Report("open_purchase_orders", "Purchase orders still to receive and/or bill, soonest due first.",
           "SELECT name AS purchase_order, supplier, transaction_date AS date, schedule_date, base_grand_total AS value, "
           "per_received, per_billed, status FROM `tabPurchase Order` WHERE company = %(company)s AND docstatus = 1 "
           "AND status IN ('To Receive and Bill', 'To Receive', 'To Bill') ORDER BY schedule_date LIMIT %(limit)s", LIMIT),
)
STOCK = (
    Report("stock_value_by_warehouse", "Stock value and quantity per warehouse (largest first).",
           "SELECT b.warehouse, SUM(b.stock_value) AS value, SUM(b.actual_qty) AS qty, COUNT(*) AS items FROM tabBin b "
           "JOIN tabWarehouse w ON w.name = b.warehouse WHERE w.company = %(company)s GROUP BY b.warehouse "
           "HAVING ABS(SUM(b.stock_value)) > 0.005 ORDER BY value DESC LIMIT %(limit)s", LIMIT, True),
    Report("top_items_by_value", "Items holding the most stock value across all warehouses.",
           "SELECT b.item_code, i.item_name, SUM(b.actual_qty) AS qty, SUM(b.stock_value) AS value FROM tabBin b "
           "JOIN tabWarehouse w ON w.name = b.warehouse JOIN tabItem i ON i.name = b.item_code "
           "WHERE w.company = %(company)s GROUP BY b.item_code, i.item_name ORDER BY value DESC LIMIT %(limit)s", LIMIT),
    Report("negative_stock", "Items whose total quantity on hand is below zero (usually a posting error).",
           "SELECT b.item_code, i.item_name, SUM(b.actual_qty) AS qty FROM tabBin b "
           "JOIN tabWarehouse w ON w.name = b.warehouse JOIN tabItem i ON i.name = b.item_code "
           "WHERE w.company = %(company)s GROUP BY b.item_code, i.item_name HAVING SUM(b.actual_qty) < 0 "
           "ORDER BY qty LIMIT %(limit)s", LIMIT),
)
HR = (
    Report("headcount_by_department", "Active employees per department.",
           "SELECT COALESCE(department, '(none)') AS department, COUNT(*) AS employees FROM tabEmployee "
           "WHERE company = %(company)s AND status = 'Active' GROUP BY department ORDER BY employees DESC LIMIT %(limit)s", LIMIT, True),
    Report("attendance_summary", "Attendance records in a period by status (Present, Absent, On Leave...).",
           "SELECT status, COUNT(*) AS records FROM tabAttendance WHERE company = %(company)s AND docstatus = 1 "
           "AND attendance_date BETWEEN %(from_date)s AND %(to_date)s GROUP BY status ORDER BY records DESC", DATES, True),
    Report("payroll_by_month", "Payroll totals per month (slips, gross, deductions, net). Aggregates only, never per person.",
           "SELECT DATE_FORMAT(posting_date, '%%Y-%%m') AS month, COUNT(*) AS slips, SUM(gross_pay) AS gross, "
           "SUM(total_deduction) AS deductions, SUM(net_pay) AS net FROM `tabSalary Slip` WHERE company = %(company)s "
           "AND docstatus = 1 AND posting_date BETWEEN %(from_date)s AND %(to_date)s GROUP BY month ORDER BY month DESC "
           "LIMIT %(limit)s", DATES_LIMIT),
)
PROJECTS = (
    Report("projects_by_status", "Projects by status with their average percent complete.",
           "SELECT status, COUNT(*) AS projects, ROUND(AVG(percent_complete), 1) AS avg_percent_complete FROM tabProject "
           "WHERE company = %(company)s GROUP BY status ORDER BY projects DESC", ("company",), True),
    Report("overdue_tasks", "Open tasks past their expected end date, oldest first.",
           "SELECT name AS task, subject, project, status, priority, exp_end_date AS due FROM tabTask "
           "WHERE company = %(company)s AND status NOT IN ('Completed', 'Cancelled') AND exp_end_date < CURDATE() "
           "ORDER BY exp_end_date LIMIT %(limit)s", LIMIT, True),
)
CRM = (
    Report("lead_funnel", "Leads created in a period by status.",
           "SELECT status, COUNT(*) AS leads FROM tabLead WHERE company = %(company)s "
           "AND DATE(creation) BETWEEN %(from_date)s AND %(to_date)s GROUP BY status ORDER BY leads DESC", DATES, True),
    Report("opportunities_by_status", "Opportunities in a period by status: count and expected amount.",
           "SELECT status, COUNT(*) AS opportunities, SUM(opportunity_amount) AS amount FROM tabOpportunity "
           "WHERE company = %(company)s AND transaction_date BETWEEN %(from_date)s AND %(to_date)s "
           "GROUP BY status ORDER BY amount DESC", DATES, True),
)
ASSETS = (
    Report("asset_summary", "Fixed assets by status: count, gross cost and current book value.",
           "SELECT status, COUNT(*) AS assets, SUM(gross_purchase_amount) AS gross_cost, SUM(value_after_depreciation) AS book_value "
           "FROM tabAsset WHERE company = %(company)s AND docstatus = 1 GROUP BY status ORDER BY gross_cost DESC", ("company",), True),
    Report("assets_by_category", "Fixed assets per category: count, gross cost and book value.",
           "SELECT asset_category, COUNT(*) AS assets, SUM(gross_purchase_amount) AS gross_cost, SUM(value_after_depreciation) AS book_value "
           "FROM tabAsset WHERE company = %(company)s AND docstatus = 1 GROUP BY asset_category ORDER BY gross_cost DESC LIMIT %(limit)s", LIMIT),
)
MANUFACTURING = (
    Report("work_orders_by_status", "Work orders planned in a period by status: count, planned and produced quantity.",
           "SELECT status, COUNT(*) AS work_orders, SUM(qty) AS planned_qty, SUM(produced_qty) AS produced_qty "
           "FROM `tabWork Order` WHERE company = %(company)s AND docstatus < 2 "
           "AND DATE(planned_start_date) BETWEEN %(from_date)s AND %(to_date)s GROUP BY status ORDER BY work_orders DESC", DATES, True),
    Report("active_boms", "Items with active, submitted bills of materials and how many each has.",
           "SELECT item, COUNT(*) AS boms FROM tabBOM WHERE company = %(company)s AND docstatus = 1 AND is_active = 1 "
           "GROUP BY item ORDER BY boms DESC LIMIT %(limit)s", LIMIT),
)


# --------------------------------------------------------------------------- module specs

_STAY = "Use only your tools; never guess or compute a figure yourself. Quote the company, currency and dates the tool returned. You are read-only. If the request is outside your area, say so briefly."


@dataclass(frozen=True)
class ModuleSpec:
    id: str
    label: str
    feature: str  # a few words, shown in the guide's ask_* description
    keywords: dict[str, int]  # phrase -> weight (multi-word phrases weigh more); matched as whole words, plurals allowed
    role: str
    build: Callable[[FinanceDB | None], Server]
    overview: tuple[tuple[str, dict], ...] = field(default=())  # no-model default calls (tool, fixed args)


def _reports(mid: str, label: str, reports: tuple[Report, ...]) -> Callable[[FinanceDB | None], Server]:
    return lambda cfg: reports_server(mid, label, reports, cfg)


def _overview(reports: tuple[Report, ...]) -> tuple[tuple[str, dict], ...]:
    return tuple((r.name, {}) for r in reports if r.overview)


MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        "accounts", "Accounts", "ledger, statements, cash, receivables and payables",
        {"profit": 2, "loss": 1, "p&l": 3, "balance sheet": 3, "trial balance": 3, "cash": 2, "bank": 2, "receivable": 3, "payable": 3,
         "debtor": 3, "creditor": 3, "aging": 3, "ageing": 3, "overdue": 1, "invoice": 2, "revenue": 2, "expense": 2, "ledger": 3, "journal": 2,
         "income": 1, "margin": 2, "owe": 2, "owed": 2, "top customer": 3, "top supplier": 3, "financial": 2, "finance": 2, "money": 1,
         "company": 3, "companies": 3},
        "Accounts, the finance agent: profit and loss, balance sheet, trial balance, cash, receivables and payables ageing, "
        "top customers/suppliers and invoice lookup. Call list_companies first if the company is unclear. " + _STAY,
        lambda cfg: finance(cfg),
        (("profit_and_loss", {}), ("cash_position", {}), ("aging", {"kind": "receivable"})),
    ),
    ModuleSpec(
        "selling", "Selling", "quotations, sales orders and what is still to deliver",
        {"quotation": 3, "quote": 2, "sales order": 3, "sell": 1, "selling": 2, "sold": 1, "sales": 1, "turnover": 2, "delivery": 1, "customer": 1,
         "open order": 3, "to deliver": 2, "pipeline": 1},
        "Selling, the sales agent: sales invoiced in a period (sales_summary: call it first for any 'sales' question, with no "
        "arguments for this month), quotations and sales orders by status, and open orders still to deliver or bill. " + _STAY,
        _selling_server, (("sales_summary", {}), *_overview(SELLING)),
    ),
    ModuleSpec(
        "buying", "Buying", "purchase orders and what is still to receive",
        {"purchase order": 3, "supplier": 1, "vendor": 2, "procurement": 3, "buying": 3, "purchase": 2, "to receive": 2, "rfq": 3},
        "Buying, the purchasing agent: purchase orders by status and open orders still to receive or bill. " + _STAY,
        _reports("buying", "Buying", BUYING), _overview(BUYING),
    ),
    ModuleSpec(
        "stock", "Stock", "inventory, warehouses and item values",
        {"stock": 3, "inventory": 3, "warehouse": 3, "item": 1, "sku": 2, "reorder": 2, "valuation": 2, "on hand": 2, "negative stock": 3},
        "Stock, the inventory agent: stock value per warehouse, the items holding most value, and negative-stock errors. " + _STAY,
        _reports("stock", "Stock", STOCK), _overview(STOCK),
    ),
    ModuleSpec(
        "hr", "HR", "employees, attendance and payroll totals",
        {"employee": 3, "staff": 2, "headcount": 3, "attendance": 3, "payroll": 3, "salary": 2, "salaries": 2, "department": 2, "hire": 1, "leave": 2, "absent": 2},
        "HR, the people agent: headcount by department, attendance, and payroll totals by month (never an individual's pay). " + _STAY,
        _reports("hr", "HR", HR), _overview(HR),
    ),
    ModuleSpec(
        "projects", "Projects", "projects and tasks",
        {"project": 3, "task": 3, "milestone": 2, "deadline": 2, "timesheet": 2, "overdue task": 3, "behind schedule": 2},
        "Projects, the project agent: projects by status and open tasks past their due date. " + _STAY,
        _reports("projects", "Projects", PROJECTS), _overview(PROJECTS),
    ),
    ModuleSpec(
        "crm", "CRM", "leads and opportunities",
        {"lead": 3, "opportunity": 3, "opportunities": 3, "prospect": 2, "funnel": 3, "crm": 3, "campaign": 1, "conversion": 2},
        "CRM, the pipeline agent: lead funnel by status and opportunities by status and amount. " + _STAY,
        _reports("crm", "CRM", CRM), _overview(CRM),
    ),
    ModuleSpec(
        "assets", "Assets", "fixed assets and depreciation",
        {"asset": 3, "depreciation": 3, "fixed asset": 3, "book value": 3, "equipment": 1},
        "Assets, the fixed-asset agent: assets by status and category with gross cost and book value. " + _STAY,
        _reports("assets", "Assets", ASSETS), _overview(ASSETS),
    ),
    ModuleSpec(
        "manufacturing", "Manufacturing", "work orders and bills of materials",
        {"work order": 3, "bom": 3, "bill of materials": 3, "production": 2, "manufacture": 3, "manufacturing": 3, "produced": 1},
        "Manufacturing, the production agent: work orders by status and which items have active BOMs. " + _STAY,
        _reports("manufacturing", "Manufacturing", MANUFACTURING), _overview(MANUFACTURING),
    ),
)


def module_by_id(mid: str) -> ModuleSpec | None:
    return next((m for m in MODULES if m.id == mid), None)


def build_servers(cfg: FinanceDB | None = None) -> dict[str, Server]:
    """module id -> its tool server: exactly what `registry()` of the agent framework needs."""
    return {m.id: m.build(cfg) for m in MODULES}
