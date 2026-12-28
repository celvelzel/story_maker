"""The HTTP contract of a turn that carries an idempotency key.

The key is claimed before the model runs: a duplicate request is told
that the request is already in progress, a reused key with a different
content is refused, and an attempt whose outcome is unknown is never run
again behind the client's back.
"""
from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient

from src.agent.contracts import AgentRun, ModelResponse, RunState, utc_now
from src.agent.model import FakeAgentModel
from src.application import turn_fingerprint
from apps.api.main import create_app


def _app(tmp_path, name="turn.db", responses=()):
    db_url = f"sqlite:///{tmp_path / name}"
    return create_app(
        model=FakeAgentModel(list(responses)),
        database_url=db_url,
        create_schema=True,
    )


def _reserve(app, session_id, *, key, message, run_id="run-1", age_seconds=0):
    """Write the row that claims one idempotency key."""
    with app.state.uow_factory() as uow:
        uow.runs.create(
            AgentRun(
                run_id=run_id,
                session_id=session_id,
                trace_id="trace-old",
                state=RunState.RUNNING,
                idempotency_key=key,
                request_fingerprint=turn_fingerprint(message),
                attempt_id="attempt-1",
                started_at=utc_now() - timedelta(seconds=age_seconds),
            )
        )
        uow.commit()


def test_a_duplicate_turn_is_answered_with_202_and_the_running_run(tmp_path):
    app = _app(tmp_path, responses=[ModelResponse(content="hello")])
    client = TestClient(app)
    session = client.post("/api/v1/sessions", json={}).json()
    _reserve(app, session["session_id"], key="turn-1", message="hi")

    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "hi"},
        headers={"Idempotency-Key": "turn-1"},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["run_id"] == "run-1"
    assert body["status"] == "in_progress"
    assert body["state"] == "running"
    assert response.headers["Retry-After"] == "1"


def test_a_reused_key_with_a_different_content_is_refused(tmp_path):
    app = _app(tmp_path, responses=[ModelResponse(content="hello")])
    client = TestClient(app)
    session = client.post("/api/v1/sessions", json={}).json()
    first = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "hi"},
        headers={"Idempotency-Key": "turn-1"},
    )
    assert first.status_code == 200

    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "something else"},
        headers={"Idempotency-Key": "turn-1"},
    )

    assert response.status_code == 409
    assert response.json()["code"] == "idempotency_conflict"
    assert response.json()["trace_id"]


def test_an_attempt_with_an_unknown_outcome_is_not_run_again(tmp_path):
    app = _app(tmp_path, responses=[ModelResponse(content="hello")])
    client = TestClient(app)
    session = client.post("/api/v1/sessions", json={}).json()
    _reserve(app, session["session_id"], key="turn-1", message="hi", age_seconds=600)

    response = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "hi"},
        headers={"Idempotency-Key": "turn-1"},
    )

    assert response.status_code == 409
    assert response.json()["code"] == "turn_outcome_unknown"


def test_an_unexpected_failure_uses_the_stable_error_envelope():
    app = create_app(model=FakeAgentModel([]))

    def boom(**kwargs):
        raise RuntimeError("the storage went away")

    app.state.sessions.submit_turn = boom
    client = TestClient(app, raise_server_exceptions=False)
    session = client.post("/api/v1/sessions", json={}).json()

    response = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "hi"})

    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert response.json()["trace_id"]
    assert "the storage went away" not in response.text
