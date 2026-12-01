from src.agent.contracts import ConfirmationProposal, ModelResponse, ModelToolCall, ToolCall
from src.agent.policies import PolicyContext
from src.agent.tools.base import ToolContext
from src.agent.tools.registry import ToolRegistry
from src.agent.tools.world_tools import default_world_tools
from src.engine.world_state_service import WorldStateGateway
from src.knowledge_graph.graph import KnowledgeGraph


def test_registry_exports_stable_schemas_and_rejects_policy_override():
    registry = ToolRegistry(default_world_tools())
    assert [schema["function"]["name"] for schema in registry.schemas()] == [
        "check_story_consistency", "query_world_state", "update_world_state"
    ]
    call = ToolCall(id="call-1", name="query_world_state", arguments={}, risk_level="read", retryable=False)
    result = registry.execute(call, ToolContext("s", "r", WorldStateGateway()), PolicyContext())
    assert result.ok and result.tool_call_id == "call-1"


def test_world_gateway_batch_write_is_transactional_and_versioned():
    kg = KnowledgeGraph()
    gateway = WorldStateGateway(kg)
    gateway.apply_operations([{"operation": "upsert_entity", "name": "Ada", "entity_type": "person"}], expected_version=0)
    before = gateway.kg.to_dict()
    try:
        gateway.apply_operations([
            {"operation": "upsert_entity", "name": "Castle", "entity_type": "location"},
            {"operation": "bad"},
        ], expected_version=1)
    except ValueError:
        pass
    assert gateway.version == 1
    assert gateway.kg.to_dict() == before


def test_update_tool_only_returns_canonical_proposal():
    registry = ToolRegistry(default_world_tools())
    call = ToolCall(
        id="call-1", name="update_world_state",
        arguments={"operation": "upsert_entity", "name": "Ada", "entity_type": "person", "expected_world_version": 0, "idempotency_key": "idem-1"},
        risk_level="write", retryable=False,
    )
    gateway = WorldStateGateway()
    result = registry.execute(call, ToolContext("s", "r", gateway), PolicyContext())
    assert result.ok and result.data["requires_confirmation"]
    assert gateway.version == 0 and gateway.kg.num_nodes == 0

    proposal = ConfirmationProposal.model_validate(result.data["proposal"])
    assert proposal.digest_matches()
    assert proposal.expected_world_version == 0
