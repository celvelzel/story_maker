from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from src.agent.contracts import ModelResponse, ModelToolCall
from src.agent.model import FakeAgentModel
from apps.api.main import create_app
from src.persistence.db import create_database_engine
from src.persistence.models import ConfirmationModel
from src.retrieval.embeddings import HashEmbedding
from src.retrieval.retriever import InMemoryVectorStore, LoreRetriever


WRITE_TOOL_CALL = ModelToolCall(
    id="c1",
    name="update_world_state",
    arguments_raw=(
        '{"operation":"upsert_entity","name":"Ada","entity_type":"person",'
        '"expected_world_version":0,"idempotency_key":"write-1"}'
    ),
)


def _confirmation_model(db_url: str) -> ConfirmationModel:
    return ConfirmationModel


def _read_stored_proposal(db_url: str, confirmation_id: str) -> dict:
    engine = create_database_engine(db_url)
    with Session(engine) as db:
        row = db.get(ConfirmationModel, confirmation_id)
        return dict(row.proposal)


def _write_stored_proposal(db_url: str, confirmation_id: str, proposal: dict) -> None:
    engine = create_database_engine(db_url)
    with Session(engine) as db:
        row = db.get(ConfirmationModel, confirmation_id)
        row.proposal = dict(proposal)
        db.commit()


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


def test_a_failed_upload_is_not_searchable():
    client = TestClient(create_app(retriever=LoreRetriever(InMemoryVectorStore(), HashEmbedding(16))))

    failed = client.post(
        "/api/v1/worlds/world-a/documents",
        content=b"",
        headers={"X-Document-Id": "rules", "X-Filename": "rules.md", "Content-Type": "text/markdown"},
    )

    assert failed.status_code == 422
    assert failed.json()["code"] == "document_index_failed"
    assert client.get("/api/v1/worlds/world-a/lore/search", params={"q": "moon gate"}).json()["insufficient_evidence"]


def test_a_replaced_document_leaves_only_the_new_version_visible():
    client = TestClient(create_app(retriever=LoreRetriever(InMemoryVectorStore(), HashEmbedding(16))))
    headers = {"X-Document-Id": "rules", "Content-Type": "text/markdown"}
    first = client.post("/api/v1/worlds/world-a/documents", content=b"# Old\nThe amber tower stands in the east.", headers={**headers, "X-Filename": "rules.md"})

    second = client.post("/api/v1/worlds/world-a/documents", content=b"# New\nThe glass tower stands in the west.", headers={**headers, "X-Filename": "rules.md"})

    citations = client.get("/api/v1/worlds/world-a/lore/search", params={"q": "amber tower"}).json()["citations"]
    assert citations
    assert all(citation["version_id"] == second.json()["version_id"] for citation in citations)
    assert first.json()["version_id"] != second.json()["version_id"]


def test_the_upload_response_reports_the_warnings_of_the_ingestion():
    client = TestClient(create_app(retriever=LoreRetriever(InMemoryVectorStore(), HashEmbedding(16))))

    uploaded = client.post(
        "/api/v1/worlds/world-a/documents",
        content=b"# Rules\nThe moon gate opens in winter.",
        headers={"X-Document-Id": "rules", "X-Filename": "rules.md", "Content-Type": "text/markdown"},
    )

    assert uploaded.status_code == 201
    assert uploaded.json()["warnings"] == []


def test_a_failed_upload_does_not_return_the_internal_reason():
    client = TestClient(create_app(retriever=LoreRetriever(InMemoryVectorStore(), HashEmbedding(16))))

    failed = client.post(
        "/api/v1/worlds/world-a/documents",
        content=b"",
        headers={"X-Document-Id": "rules", "X-Filename": "rules.md", "Content-Type": "text/markdown"},
    )

    assert failed.status_code == 422
    assert failed.json()["code"] == "document_index_failed"
    assert failed.json()["message"] == "Document indexing failed"
    assert "document is empty" not in failed.json()["message"]


def test_a_broken_vector_store_is_not_reported_as_no_evidence():
    class FlakyStore(InMemoryVectorStore):
        broken = False

        def search(self, **kwargs):
            if self.broken:
                raise RuntimeError("the vector store is unreachable")
            return super().search(**kwargs)

    store = FlakyStore()
    client = TestClient(create_app(retriever=LoreRetriever(store, HashEmbedding(16))))
    client.post(
        "/api/v1/worlds/world-a/documents",
        content=b"# Rules\nThe moon gate opens in winter.",
        headers={"X-Document-Id": "rules", "X-Filename": "rules.md", "Content-Type": "text/markdown"},
    )
    store.broken = True

    response = client.get("/api/v1/worlds/world-a/lore/search", params={"q": "moon gate"})

    assert response.status_code == 503
    assert response.json()["code"] == "retrieval_failed"
    assert response.json()["trace_id"]


def test_api_validation_errors_use_stable_envelope():
    client = TestClient(create_app())
    response = client.post("/api/v1/sessions", json={"genre": ""}, headers={"X-Trace-Id": "trace-test"})
    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"
    assert response.json()["trace_id"] == "trace-test"


def test_api_rejects_a_tampered_confirmation(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'tamper.db'}"
    client = TestClient(
        create_app(
            model=FakeAgentModel([ModelResponse(tool_calls=[WRITE_TOOL_CALL])]),
            database_url=db_url,
            create_schema=True,
        )
    )
    session = client.post("/api/v1/sessions", json={}).json()
    turn = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "add Ada"}).json()
    confirmation_id = turn["confirmation"]["confirmation_id"]

    stored = _read_stored_proposal(db_url, confirmation_id)
    stored["canonical_arguments"] = {**stored["canonical_arguments"], "name": "Eve"}
    _write_stored_proposal(db_url, confirmation_id, stored)

    response = client.post(f"/api/v1/confirmations/{confirmation_id}/approve")

    assert response.status_code == 409
    assert response.json()["code"] == "confirmation_tampered"


def test_api_expires_a_confirmation_past_its_deadline(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'expiry.db'}"
    client = TestClient(
        create_app(
            model=FakeAgentModel([ModelResponse(tool_calls=[WRITE_TOOL_CALL])]),
            database_url=db_url,
            create_schema=True,
        )
    )
    session = client.post("/api/v1/sessions", json={}).json()
    turn = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "add Ada"}).json()
    confirmation_id = turn["confirmation"]["confirmation_id"]

    stored = _read_stored_proposal(db_url, confirmation_id)
    stored["expires_at"] = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    _write_stored_proposal(db_url, confirmation_id, stored)

    response = client.post(f"/api/v1/confirmations/{confirmation_id}/approve")

    assert response.status_code == 200
    assert response.json()["status"] == "expired"
    assert client.get(f"/api/v1/sessions/{session['session_id']}").json()["world_version"] == 0


def test_api_rejecting_a_confirmation_fails_the_run():
    client = TestClient(create_app(model=FakeAgentModel([ModelResponse(tool_calls=[WRITE_TOOL_CALL])])))
    session = client.post("/api/v1/sessions", json={}).json()
    turn = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "add Ada"}).json()
    confirmation_id = turn["confirmation"]["confirmation_id"]

    rejected = client.post(f"/api/v1/confirmations/{confirmation_id}/reject")

    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    trace = client.get(f"/api/v1/runs/{turn['run_id']}/trace").json()
    assert trace["termination_reason"] == "confirmation_rejected"
    assert client.get(f"/api/v1/sessions/{session['session_id']}").json()["world_version"] == 0


def test_turn_response_exposes_the_contract_fields_only():
    client = TestClient(create_app(model=FakeAgentModel([ModelResponse(content="hello")])))
    session = client.post("/api/v1/sessions", json={}).json()

    body = client.post(f"/api/v1/sessions/{session['session_id']}/turns", json={"message": "hi"}).json()

    assert set(body) == {"run_id", "trace_id", "state", "termination_reason", "text", "confirmation", "tool_results"}
    assert body["text"] == "hello"


def test_a_turn_carries_the_request_trace_id():
    client = TestClient(create_app(model=FakeAgentModel([ModelResponse(content="hello")])))
    session = client.post("/api/v1/sessions", json={}).json()

    body = client.post(
        f"/api/v1/sessions/{session['session_id']}/turns",
        json={"message": "hi"},
        headers={"X-Trace-Id": "trace-1"},
    ).json()

    assert body["trace_id"] == "trace-1"


def test_a_refused_use_case_uses_the_stable_error_envelope():
    client = TestClient(create_app())

    response = client.get("/api/v1/sessions/missing", headers={"X-Trace-Id": "trace-1"})

    assert response.status_code == 404
    assert response.json() == {
        "code": "not_found",
        "message": "Session not found",
        "trace_id": "trace-1",
        "details": [],
    }
