from fastapi.testclient import TestClient

from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.model import FakeAgentModel
from apps.api.main import create_app
from src.retrieval.embeddings import HashEmbedding
from src.retrieval.retriever import InMemoryVectorStore, LoreRetriever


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


def test_api_sqlalchemy_backend_persists_idempotent_turn(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'api.db'}"
    app = create_app(model=FakeAgentModel([ModelResponse(content="persisted")]), database_url=db_url, create_schema=True)
    client = TestClient(app)
    session = client.post("/api/v1/sessions", json={}).json()
    first = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "hello"},
        headers={"Idempotency-Key": "turn-1"},
    ).json()

    restarted = TestClient(create_app(model=FakeAgentModel([]), database_url=db_url))
    second = restarted.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "hello"},
        headers={"Idempotency-Key": "turn-1"},
    ).json()
    assert second == first
    assert restarted.get(f"/api/v1/sessions/{session['session_id']}").json()["world_version"] == 0


def test_api_confirmation_survives_restart_and_validates_once(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'confirm.db'}"
    app = create_app(
        model=FakeAgentModel([ModelResponse(tool_calls=[ModelToolCall(id="c1", name="update_world_state", arguments_raw='{"operation":"upsert_entity","name":"Ada","entity_type":"person","expected_world_version":0,"idempotency_key":"write-1"}')])]),
        database_url=db_url,
        create_schema=True,
    )
    client = TestClient(app)
    session = client.post("/api/v1/sessions", json={}).json()
    turn = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "add Ada"}).json()
    confirmation_id = turn["confirmation"]["confirmation_id"]

    restarted = TestClient(create_app(model=FakeAgentModel([]), database_url=db_url))
    approved = restarted.post(f"/api/v1/confirmations/{confirmation_id}/approve").json()
    assert approved["world_version"] == 1
    assert restarted.get(f"/api/v1/sessions/{session['session_id']}").json()["world_version"] == 1
    assert restarted.post(f"/api/v1/confirmations/{confirmation_id}/approve").status_code == 409


def test_api_lore_ingestion_and_search_are_world_scoped():
    retriever = LoreRetriever(InMemoryVectorStore(), HashEmbedding(16))
    client = TestClient(create_app(retriever=retriever))
    uploaded = client.post(
        "/api/v1/worlds/world-a/documents",
        content=b"# Rules\nThe moon gate opens in winter.",
        headers={"X-Document-Id": "rules", "X-Filename": "rules.md", "Content-Type": "text/markdown"},
    )
    assert uploaded.status_code == 201
    assert client.get("/api/v1/worlds/world-a/documents").json()["documents"][0]["status"] == "active"
    result = client.get("/api/v1/worlds/world-a/lore/search", params={"q": "moon gate"}).json()
    assert result["citations"]
    assert client.get("/api/v1/worlds/world-b/lore/search", params={"q": "moon gate"}).json()["insufficient_evidence"]


def test_api_validation_errors_use_stable_envelope():
    client = TestClient(create_app())
    response = client.post("/api/v1/sessions", json={"genre": ""}, headers={"X-Trace-Id": "trace-test"})
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["trace_id"] == "trace-test"
