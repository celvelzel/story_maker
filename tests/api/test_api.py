from fastapi.testclient import TestClient

from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.model import FakeAgentModel
from apps.api.main import create_app


def test_health_session_turn_and_sse():
    app = create_app(model=FakeAgentModel([ModelResponse(content="hello")]))
    client = TestClient(app)
    assert client.get("/health/live").json()["status"] == "ok"
    session = client.post("/api/v1/sessions", json={"genre": "fantasy"}).json()
    response = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "hi"})
    assert response.status_code == 200
    body = response.json()
    assert body["state"] == "completed"
    assert client.get(f"/api/v1/runs/{body['run_id']}/trace").json()["trace_id"] == body["trace_id"]
    assert "run_started" in client.get(f"/api/v1/runs/{body['run_id']}/events").text


def test_api_write_turn_requires_confirmation_then_commits_once():
    model = FakeAgentModel([ModelResponse(tool_calls=[ModelToolCall(id="c1", name="update_world_state", arguments_raw='{"operation":"upsert_entity","name":"Ada","entity_type":"person","expected_world_version":0,"idempotency_key":"i1"}')])])
    client = TestClient(create_app(model=model))
    session = client.post("/api/v1/sessions", json={}).json()
    turn = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "add Ada"}).json()
    confirmation_id = turn["confirmation"]["confirmation_id"]
    approved = client.post(f"/api/v1/confirmations/{confirmation_id}/approve").json()
    assert approved["world_version"] == 1
    assert client.post(f"/api/v1/confirmations/{confirmation_id}/approve").status_code == 409
