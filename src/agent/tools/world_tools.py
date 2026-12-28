"""Built-in world-state tools with strict allowlists."""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.agent.contracts import (
    AgentErrorObject,
    ConfirmationProposal,
    ToolResult,
    proposal_digest,
    utc_now,
)
from src.agent.tools.base import ToolContext, ToolDefinition
from src.engine.world_state_service import WorldQuery


class QueryWorldStateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_name: Optional[str] = Field(default=None, max_length=200)
    entity_type: Optional[str] = Field(default=None, max_length=50)
    relation_type: Optional[str] = Field(default=None, max_length=80)
    turn: Optional[int] = Field(default=None, ge=0)
    limit: int = Field(default=20, ge=1, le=100)


def query_world_state(args: QueryWorldStateArgs, context: ToolContext) -> ToolResult:
    data = context.world.query(WorldQuery(**args.model_dump()))
    return ToolResult(tool_call_id="pending", name="query_world_state", ok=True, data=data)


class CheckConsistencyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_story: str = Field(min_length=1, max_length=20_000)


def check_story_consistency(args: CheckConsistencyArgs, context: ToolContext) -> ToolResult:
    try:
        data = context.world.check_consistency(args.candidate_story)
    except ValueError as exc:
        return ToolResult(tool_call_id="pending", name="check_story_consistency", ok=False, error=AgentErrorObject(code="invalid_arguments", stage="tool_validation", message=str(exc)))
    return ToolResult(tool_call_id="pending", name="check_story_consistency", ok=True, data=data)


#: The types an Agent may write.  This is the write permission of the tool,
#: not the vocabulary of the world.  The vocabulary lives in
#: ``settings.KG_ENTITY_TYPES`` and ``settings.KG_RELATION_TYPES`` and may
#: grow when the world needs a new kind of fact; a new type never grants the
#: Agent the right to write it, and a removed type never takes a permission
#: away.  The two sets only have to stay compatible: every type the Agent
#: may write must also be one the knowledge graph can store without
#: degrading it.
WRITABLE_ENTITY_TYPES = frozenset({"person", "location", "item", "creature", "event"})
WRITABLE_RELATION_TYPES = frozenset({
    "located_at", "possesses", "ally_of", "enemy_of", "knows", "part_of",
    "caused_by", "has_attribute", "causes", "prevents", "enables", "follows",
})


class UpdateWorldStateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: Literal["upsert_entity", "set_entity_status", "upsert_relation"]
    name: Optional[str] = Field(default=None, max_length=200)
    entity_type: Optional[str] = None
    description: str = Field(default="", max_length=2_000)
    status: Dict[str, str] = Field(default_factory=dict)
    source: Optional[str] = Field(default=None, max_length=200)
    target: Optional[str] = Field(default=None, max_length=200)
    relation: Optional[str] = None
    context: str = Field(default="", max_length=2_000)
    confidence: float = Field(default=1.0, ge=0, le=1)
    expected_world_version: int = Field(ge=0)
    idempotency_key: str = Field(min_length=1, max_length=200)


def update_world_state(args: UpdateWorldStateArgs, context: ToolContext) -> ToolResult:
    if args.operation == "upsert_entity" and (not args.name or args.entity_type not in WRITABLE_ENTITY_TYPES):
        return _invalid("upsert_entity requires an allowlisted name and entity_type")
    if args.operation == "set_entity_status" and (not args.name or not args.status):
        return _invalid("set_entity_status requires name and status")
    if args.operation == "upsert_relation" and (not args.source or not args.target or args.relation not in WRITABLE_RELATION_TYPES):
        return _invalid("upsert_relation requires source, target and allowlisted relation")
    canonical = args.model_dump(exclude_none=True)
    proposal = ConfirmationProposal(
        confirmation_id=str(uuid4()), run_id=context.run_id, session_id=context.session_id,
        tool_call_id="pending", tool_name="update_world_state", canonical_arguments=canonical,
        proposal_hash=proposal_digest(canonical), expected_world_version=args.expected_world_version,
        idempotency_key=args.idempotency_key, expires_at=utc_now() + timedelta(minutes=10),
    )
    return ToolResult(tool_call_id="pending", name="update_world_state", ok=True, data={"requires_confirmation": True, "proposal": proposal.model_dump(mode="json")})


def _invalid(message: str) -> ToolResult:
    return ToolResult(tool_call_id="pending", name="update_world_state", ok=False, error=AgentErrorObject(code="invalid_arguments", stage="tool_validation", message=message))


def default_world_tools() -> list[ToolDefinition]:
    return [
        ToolDefinition("query_world_state", "Read current dynamic story world state.", QueryWorldStateArgs, query_world_state),
        ToolDefinition(
            "check_story_consistency",
            "Check candidate story text for rule and timeline contradictions without changing world state.",
            CheckConsistencyArgs,
            check_story_consistency,
        ),
        ToolDefinition("update_world_state", "Propose a constrained world-state update; confirmation is required.", UpdateWorldStateArgs, update_world_state, risk_level="write", requires_confirmation=True),
    ]
