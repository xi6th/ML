"""The ERP agents: one read-only specialist per ERPNext module, and a router that assigns tasks to them.

Served when AGENT_PROFILE=erp (see profile.py).

    finance.py       the Accounts tools: statements from the general ledger, cash, ageing, top parties
    modules.py       the module specs (Selling, Buying, Stock, HR, Projects, CRM, Assets, Manufacturing) and
                     their canned reports; build_servers() is the registry of tool servers
    orchestrator.py  plan(): keyword routing of a task to modules; dispatch(): run them in parallel

Database: FIN_DB_HOST / FIN_DB_PORT / FIN_DB_NAME / FIN_DB_USER / FIN_DB_PASSWORD, a SELECT-only user.
Needs `pymysql`. Nothing here can change ERP data.
"""
