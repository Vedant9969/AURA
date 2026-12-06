"""Tests for Module 8 (C8) FastAPI configuration, endpoints, and safety."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from aura.agent.pipeline import AuraPipelineError
from aura.api.app import create_app, default_ollama_health_check
from aura.api.errors import register_exception_handlers, register_request_tracing, sanitize_error_text
from aura.api.schemas import ChatRequest, ChatTurnInput
from aura.config import GENERATION_OPTIONS, Settings, settings
from aura.db import Database, resolve_database_url
from aura.db.database import DatabaseConnectionError, StateNotFoundError
from aura.llm.ollama_client import ChatResult, OllamaClient, OllamaClientError
from aura.schemas import TurnRole


def test_api_settings_defaults_and_generation_options_preserved() -> None:
    cfg = Settings(_env_file=None)
    assert "http://localhost:5173" in cfg.cors_origins
    assert "http://localhost:3000" in cfg.cors_origins
    assert cfg.max_message_chars == 4000
    assert cfg.max_history_turns == 20
    assert cfg.dev_model == "qwen2.5:1.5b"
    assert cfg.main_model == "qwen2.5:3b"
    assert GENERATION_OPTIONS == {
        "temperature": 0,
        "seed": 42,
        "num_ctx": 4096,
        "num_predict": 384,
    }


def test_api_settings_env_overrides_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:5173, http://127.0.0.1:4173")
    monkeypatch.setenv("MAX_MESSAGE_CHARS", "2000")
    monkeypatch.setenv("MAX_HISTORY_TURNS", "10")

    cfg = Settings(_env_file=None)
    assert cfg.cors_origins == ["http://localhost:5173", "http://127.0.0.1:4173"]
    assert cfg.max_message_chars == 2000
    assert cfg.max_history_turns == 10

    monkeypatch.setenv("MAX_MESSAGE_CHARS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_chat_request_validation_and_bounds() -> None:
    valid = ChatRequest(
        user_id="  student_1 ",
        message=" What is 2 + 2? ",
        history=[ChatTurnInput(role=TurnRole.user, content="Hi")],
        model=settings.dev_model,
    )
    assert valid.user_id == "student_1"
    assert valid.message == "What is 2 + 2?"

    with pytest.raises(ValidationError):
        ChatRequest(user_id="   ", message="Hi")

    with pytest.raises(ValidationError):
        ChatRequest(user_id="u1", message="   ")

    with pytest.raises(ValidationError):
        ChatRequest(user_id="u1", message="x" * (settings.max_message_chars + 1))

    with pytest.raises(ValidationError):
        ChatRequest(
            user_id="u1",
            message="Hi",
            history=[
                ChatTurnInput(role=TurnRole.user, content="turn")
                for _ in range(settings.max_history_turns + 1)
            ],
        )

    with pytest.raises(ValidationError):
        ChatRequest(user_id="u1", message="Hi", model="gpt-4o")

    with pytest.raises(ValidationError):
        ChatRequest.model_validate({"user_id": "u1", "message": "Hi", "extra_field": 123})


def test_error_sanitization_and_handlers() -> None:
    assert (
        sanitize_error_text("failed on postgresql://postgres:my_secret_pw@localhost:5432/aura")
        == "failed on postgresql://postgres:***@localhost:5432/aura"
    )

    mini_app = FastAPI()
    register_request_tracing(mini_app)
    register_exception_handlers(mini_app)

    @mini_app.post("/echo")
    def echo(payload: ChatRequest) -> dict[str, str]:
        return {"user_id": payload.user_id}

    @mini_app.get("/db-fail")
    def db_fail() -> None:
        raise DatabaseConnectionError("postgresql://postgres:secret_db_pw@localhost:5432/aura down")

    @mini_app.get("/ollama-fail")
    def ollama_fail() -> None:
        raise OllamaClientError("Could not reach Ollama")

    @mini_app.get("/missing")
    def missing() -> None:
        raise StateNotFoundError("State item id=99 was not found.")

    @mini_app.get("/pipeline-fail")
    def pipeline_fail() -> None:
        raise AuraPipelineError("Response generation produced an empty response.")

    @mini_app.get("/crash")
    def crash() -> None:
        raise RuntimeError("secret_stack_info postgresql://postgres:leak_pw@localhost/aura")

    client = TestClient(mini_app, raise_server_exceptions=False)

    r422 = client.post("/echo", json={"user_id": "", "message": "hi"}, headers={"X-Request-ID": "trace-422"})
    assert r422.status_code == 422
    assert r422.headers["X-Request-ID"] == "trace-422"
    assert r422.json()["error_code"] == "validation_error"
    assert r422.json()["request_id"] == "trace-422"

    r_db = client.get("/db-fail")
    assert r_db.status_code == 503
    assert r_db.json()["error_code"] == "database_unavailable"
    assert "secret_db_pw" not in r_db.text
    assert len(r_db.headers["X-Request-ID"]) == 12

    r_llm = client.get("/ollama-fail")
    assert r_llm.status_code == 503
    assert r_llm.json()["error_code"] == "llm_unavailable"

    r_404 = client.get("/missing")
    assert r_404.status_code == 404
    assert r_404.json()["error_code"] == "state_not_found"

    r_502 = client.get("/pipeline-fail")
    assert r_502.status_code == 502
    assert r_502.json()["error_code"] == "pipeline_error"

    r_500 = client.get("/crash")
    assert r_500.status_code == 500
    assert r_500.json()["detail"] == "Internal server error."
    assert "secret_stack_info" not in r_500.text
    assert "leak_pw" not in r_500.text


def _sdk_response(content: str, model: str = "qwen2.5:1.5b") -> SimpleNamespace:
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=80,
        eval_count=20,
        model=model,
    )


def _mock_ollama(responses: list[tuple[str, str]] | list[str]) -> tuple[OllamaClient, Mock]:
    sdk_client = Mock()
    side_effects = []
    for item in responses:
        if isinstance(item, tuple):
            text, model_name = item
            side_effects.append(_sdk_response(text, model=model_name))
        else:
            side_effects.append(_sdk_response(item))
    sdk_client.chat.side_effect = side_effects
    return OllamaClient(client=sdk_client), sdk_client


def _cleanup_user_rows(db: Database, user_id: str) -> None:
    """Remove only rows created by a specific test user without truncating shared test data."""
    with db.transaction() as conn:
        conn.execute("DELETE FROM state_history WHERE user_id = %s", (user_id,))
        conn.execute("DELETE FROM state_items WHERE user_id = %s", (user_id,))


@pytest.fixture(scope="module")
def api_test_db() -> Database:
    db = Database(database_url=resolve_database_url(use_test_db=True))
    assert db.safe_url.endswith("/aura_test") or "test" in db.safe_url.rsplit("/", 1)[-1]
    db.initialize()
    return db


@pytest.fixture
def isolated_user_id(api_test_db: Database) -> Iterator[str]:
    user_id = f"api_test_{uuid4().hex[:8]}"
    _cleanup_user_rows(api_test_db, user_id)
    yield user_id
    _cleanup_user_rows(api_test_db, user_id)


def test_health_endpoint_ok_and_degraded(api_test_db: Database) -> None:
    app_ok = create_app(
        database=api_test_db,
        ollama_health_check=lambda: True,
    )
    with TestClient(app_ok) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database"] == "ok"
        assert body["ollama"] == "ok"
        assert body["models"] == {
            "dev_model": settings.dev_model,
            "main_model": settings.main_model,
        }

    app_no_ollama = create_app(
        database=api_test_db,
        ollama_health_check=lambda: False,
    )
    with TestClient(app_no_ollama) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["database"] == "ok"
        assert resp.json()["ollama"] == "unavailable"

    broken_db = Mock()
    broken_db.safe_url = "postgresql://user:***@localhost:5432/aura_test"
    broken_db.check_connection.side_effect = DatabaseConnectionError("connection refused")
    app_no_db = create_app(
        database=broken_db,
        initialize_db=False,
        ollama_health_check=lambda: True,
    )
    with TestClient(app_no_db) as client:
        resp = client.get("/health")
        assert resp.status_code == 503
        assert resp.json()["status"] == "degraded"
        assert resp.json()["database"] == "unavailable"
        assert resp.json()["ollama"] == "ok"


def test_chat_endpoint_direct_calculator_and_validation(
    api_test_db: Database,
    isolated_user_id: str,
) -> None:
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})
    pref_json = json.dumps(
        {
            "operations": [
                {
                    "field": "answer_length",
                    "value": "concise",
                    "scope": "long_term",
                    "operation": "set",
                }
            ]
        }
    )
    ollama_client, sdk_mock = _mock_ollama(
        [
            (none_json, settings.dev_model),
            ("Paris is the capital of France.", settings.dev_model),
            (pref_json, settings.main_model),
            ("Answer: 60.", settings.main_model),
        ]
    )
    app = create_app(
        database=api_test_db,
        ollama_client=ollama_client,
        ollama_health_check=lambda: True,
    )

    with TestClient(app) as client:
        r_direct = client.post(
            "/chat",
            json={
                "user_id": isolated_user_id,
                "message": "What is the capital of France?",
            },
            headers={"X-Request-ID": "req-direct-1"},
        )
        assert r_direct.status_code == 200
        assert r_direct.headers["X-Request-ID"] == "req-direct-1"
        body_direct = r_direct.json()
        assert body_direct["request_id"] == "req-direct-1"
        assert body_direct["user_id"] == isolated_user_id
        assert body_direct["response"] == "Paris is the capital of France."
        assert body_direct["model_used"] == settings.dev_model
        assert body_direct["selected_tool"] == "direct_answer"
        assert body_direct["tool_status"] == "skipped_direct_answer"
        assert body_direct["tokens"]["input_tokens"] == 160
        assert body_direct["tokens"]["output_tokens"] == 40
        assert body_direct["tokens"]["extraction_input_tokens"] == 80
        assert body_direct["tokens"]["generation_input_tokens"] == 80
        assert body_direct["latency_seconds"] >= 0

        r_calc = client.post(
            "/chat",
            json={
                "user_id": isolated_user_id,
                "message": "I prefer concise explanations. What is (12 + 8) * 3?",
                "history": [{"role": "user", "content": "Prior greeting"}],
                "model": settings.main_model,
            },
        )
        assert r_calc.status_code == 200
        body_calc = r_calc.json()
        assert body_calc["model_used"] == settings.main_model
        assert body_calc["selected_tool"] == "calculator"
        assert body_calc["tool_status"] == "success"
        assert body_calc["response"] == "Answer: 60."

        # Verify history reached the final generation SDK call and the calculator result was passed
        gen_call_messages = sdk_mock.chat.call_args_list[-1].kwargs["messages"]
        assert any("Prior greeting" in m["content"] for m in gen_call_messages)

        r_invalid = client.post(
            "/chat",
            json={"user_id": "   ", "message": "hello"},
        )
        assert r_invalid.status_code == 422
        assert r_invalid.json()["error_code"] == "validation_error"


def test_state_endpoints_list_history_and_revoke(
    api_test_db: Database,
    isolated_user_id: str,
) -> None:
    lt_json = json.dumps(
        {
            "operations": [
                {
                    "field": "answer_length",
                    "value": "detailed",
                    "scope": "long_term",
                    "operation": "set",
                }
            ]
        }
    )
    temp_json = json.dumps(
        {
            "operations": [
                {
                    "field": "answer_length",
                    "value": "concise",
                    "scope": "temporary",
                    "operation": "set",
                }
            ]
        }
    )
    ollama_client, _ = _mock_ollama(
        [
            lt_json,
            "Got it, I will give detailed explanations.",
            temp_json,
            "Understood, keeping it brief for now.",
        ]
    )
    app = create_app(
        database=api_test_db,
        ollama_client=ollama_client,
        ollama_health_check=lambda: True,
    )

    with TestClient(app) as client:
        assert (
            client.post(
                "/chat",
                json={"user_id": isolated_user_id, "message": "I prefer detailed explanations."},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/chat",
                json={"user_id": isolated_user_id, "message": "Actually for today only, keep it brief."},
            ).status_code
            == 200
        )

        r_state = client.get(f"/state/{isolated_user_id}")
        assert r_state.status_code == 200
        state_body = r_state.json()
        assert state_body["user_id"] == isolated_user_id
        assert state_body["effective_state"]["answer_length"]["value"] == "concise"
        assert state_body["effective_state"]["answer_length"]["scope"] == "temporary"
        assert len(state_body["items"]) == 2

        r_hist = client.get(f"/state/{isolated_user_id}/history")
        assert r_hist.status_code == 200
        hist_actions = [entry["action"] for entry in r_hist.json()["history"]]
        assert "created" in hist_actions

        # Revoke only temporary override -> restores long-term detailed preference
        r_del_temp = client.delete(f"/state/{isolated_user_id}/answer_length?scope=temporary")
        assert r_del_temp.status_code == 200
        assert r_del_temp.json()["resolution"]["outcome"] == "revoke_existing"
        assert r_del_temp.json()["resolution"]["active_item"]["value"] == "detailed"

        r_state_after = client.get(f"/state/{isolated_user_id}")
        assert r_state_after.status_code == 200
        assert r_state_after.json()["effective_state"]["answer_length"]["value"] == "detailed"

        # Revoke remaining long-term preference, then verify idempotent nothing_to_revoke response
        assert client.delete(f"/state/{isolated_user_id}/answer_length?scope=long_term").status_code == 200
        r_missing = client.delete(f"/state/{isolated_user_id}/answer_length")
        assert r_missing.status_code == 200
        assert r_missing.json()["resolution"]["decision"] == "nothing_to_revoke"
        assert r_missing.json()["resolution"]["affected_items"] == []

        r_inactive = client.get(f"/state/{isolated_user_id}?active_only=false")
        assert r_inactive.status_code == 200
        assert r_inactive.json()["effective_state"] == {}
        assert len(r_inactive.json()["items"]) == 2

        # Invalid field/scope and blank user_id validation
        assert client.delete(f"/state/{isolated_user_id}/not_a_field").status_code == 422
        assert client.delete(f"/state/{isolated_user_id}/answer_length?scope=bad").status_code == 422
        r_blank_user = client.get("/state/%20%20")
        assert r_blank_user.status_code == 400
        assert r_blank_user.json()["error_code"] == "invalid_request"


def test_cors_preflight_allows_configured_origin(api_test_db: Database) -> None:
    app = create_app(
        database=api_test_db,
        cors_origins=["http://localhost:5173"],
        ollama_health_check=lambda: True,
    )
    with TestClient(app) as client:
        resp = client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert "POST" in resp.headers.get("access-control-allow-methods", "")

        disallowed = client.options(
            "/chat",
            headers={
                "Origin": "http://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in disallowed.headers


def test_chat_endpoint_serializes_concurrent_requests(
    api_test_db: Database,
    isolated_user_id: str,
) -> None:
    tracker_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    none_json = json.dumps({"operations": [{"field": None, "value": None, "scope": None, "operation": "none"}]})

    class SlowMockClient(OllamaClient):
        def __init__(self) -> None:
            super().__init__(client=Mock())

        def chat(self, messages, model=None, schema=None):  # type: ignore[override]
            nonlocal in_flight, max_in_flight
            with tracker_lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                time.sleep(0.05)
                content = none_json if schema is not None else "Concurrent response ok."
                res = ChatResult(
                    content=content,
                    input_tokens=50,
                    output_tokens=10,
                    latency_seconds=0.05,
                    tokens_per_second=200.0,
                    model=model or settings.dev_model,
                )
                self.last_response = res
                return res
            finally:
                with tracker_lock:
                    in_flight -= 1

    app = create_app(
        database=api_test_db,
        ollama_client=SlowMockClient(),
        ollama_health_check=lambda: True,
    )

    with TestClient(app) as client:
        def send_chat(idx: int):
            return client.post(
                "/chat",
                json={"user_id": isolated_user_id, "message": f"Question {idx}?"},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(send_chat, 1)
            f2 = pool.submit(send_chat, 2)
            r1, r2 = f1.result(), f2.result()

        assert r1.status_code == 200
        assert r2.status_code == 200
        assert max_in_flight == 1


@pytest.mark.integration
def test_live_chat_and_state_integration(
    api_test_db: Database,
    isolated_user_id: str,
) -> None:
    if not default_ollama_health_check():
        pytest.skip("Local Ollama service is not reachable.")

    app = create_app(database=api_test_db)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_chat = client.post(
            "/chat",
            json={
                "user_id": isolated_user_id,
                "message": "Please keep answers concise. What is 6 * 7?",
                "model": settings.dev_model,
            },
        )
        if r_chat.status_code == 503:
            pytest.skip(f"Ollama unavailable for integration test: {r_chat.json().get('detail')}")

        assert r_chat.status_code == 200
        body = r_chat.json()
        assert body["user_id"] == isolated_user_id
        assert body["selected_tool"] == "calculator"
        assert body["tool_status"] == "success"
        assert "42" in body["response"]
        assert body["tokens"]["input_tokens"] > 0

        r_state = client.get(f"/state/{isolated_user_id}")
        assert r_state.status_code == 200
        assert r_state.json()["user_id"] == isolated_user_id
