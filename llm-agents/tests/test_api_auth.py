"""The bearer-token gate (AGENT_API_TOKEN) on the endpoints added after the first public release.

Gated: /agent*, /analyze/excel, /analyze/pdf, /v1/*.  Deliberately open, as before: /health, /ask, /ask/stream.
The model is never loaded (TestClient without the lifespan), so these run in a second.
"""
import pytest
from fastapi.testclient import TestClient

import api

GATED = [
    ("get", "/agent/agents"),
    ("post", "/agent"),
    ("post", "/analyze/excel"),
    ("post", "/analyze/pdf"),
    ("get", "/v1/models"),
    ("post", "/v1/chat/completions"),
]
OPEN = [("get", "/health"), ("post", "/ask"), ("post", "/ask/stream")]
GOOD = {"Authorization": "Bearer t0ken-for-tests"}


@pytest.fixture
def client():
    return TestClient(api.app)  # not entered as a context manager: no lifespan, no model load


@pytest.mark.parametrize("method,path", GATED)
def test_gated_endpoints_reject_a_missing_or_wrong_token(client, monkeypatch, method, path):
    monkeypatch.setenv("AGENT_API_TOKEN", "t0ken-for-tests")
    assert getattr(client, method)(path).status_code == 401
    assert getattr(client, method)(path, headers={"Authorization": "Bearer nope"}).status_code == 401
    assert getattr(client, method)(path, headers={"Authorization": "t0ken-for-tests"}).status_code == 401  # not a Bearer header


@pytest.mark.parametrize("method,path", GATED)
def test_gated_endpoints_are_open_when_no_token_is_configured(client, monkeypatch, method, path):
    monkeypatch.delenv("AGENT_API_TOKEN", raising=False)
    assert getattr(client, method)(path).status_code != 401


@pytest.mark.parametrize("method,path", GATED)
def test_a_good_token_gets_past_the_gate(client, monkeypatch, method, path):
    monkeypatch.setenv("AGENT_API_TOKEN", "t0ken-for-tests")
    assert getattr(client, method)(path, headers=GOOD).status_code != 401


@pytest.mark.parametrize("method,path", OPEN)
def test_the_original_endpoints_stay_open_even_with_a_token_set(client, monkeypatch, method, path):
    monkeypatch.setenv("AGENT_API_TOKEN", "t0ken-for-tests")
    assert getattr(client, method)(path).status_code != 401


def test_every_non_original_route_is_gated():
    """If a new route is added to the API, it must be gated or consciously added to the open list."""
    paths = set(api.app.openapi()["paths"])
    expected_open = {p for _, p in OPEN} | {"/docs", "/openapi.json", "/redoc"}
    assert paths - expected_open == {p for _, p in GATED}
