"""Transactional adapter around the legacy NetworkX KnowledgeGraph."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.knowledge_graph.conflict_detector import ConflictDetector
from src.knowledge_graph.graph import KnowledgeGraph


@dataclass(frozen=True)
class WorldQuery:
    entity_name: Optional[str] = None
    entity_type: Optional[str] = None
    relation_type: Optional[str] = None
    turn: Optional[int] = None
    limit: int = 20


class WorldStateGateway:
    """Provides bounded reads and all-or-nothing writes for Agent tools."""

    def __init__(self, kg: Optional[KnowledgeGraph] = None, *, version: int = 0):
        self._kg = kg or KnowledgeGraph()
        self._version = version

    @property
    def version(self) -> int:
        return self._version

    @property
    def kg(self) -> KnowledgeGraph:
        return self._kg

    def query(self, query: WorldQuery) -> Dict[str, Any]:
        limit = max(1, min(query.limit, 100))
        entities: List[Dict[str, Any]] = []
        for key, data in self._kg.graph.nodes(data=True):
            if query.entity_name and query.entity_name.strip().lower() not in key:
                continue
            if query.entity_type and data.get("entity_type") != query.entity_type:
                continue
            entity = {"key": key, **copy.deepcopy(dict(data))}
            if query.turn is not None:
                entity["status_at_turn"] = self._kg.get_entity_status_at_turn(key, query.turn)
            entities.append(entity)
        relations: List[Dict[str, Any]] = []
        for source, target, data in self._kg.graph.edges(data=True):
            if query.relation_type and data.get("relation") != query.relation_type:
                continue
            relations.append({"source": source, "target": target, **copy.deepcopy(dict(data))})
        return {
            "world_version": self._version,
            "count": min(limit, len(entities)) + min(limit, len(relations)),
            "entities": entities[:limit],
            "relations": relations[:limit],
            "history": self._kg.get_timeline(limit) if query.turn is not None else [],
        }

    def check_consistency(self, candidate_story: str) -> Dict[str, Any]:
        if not candidate_story.strip() or len(candidate_story) > 20_000:
            raise ValueError("candidate_story must contain 1-20000 characters")
        snapshot = self._kg.to_dict()
        conflicts = ConflictDetector(self._kg).check_all(candidate_story)
        # Defensive invariant: a read-only check cannot mutate the graph.
        if self._kg.to_dict() != snapshot:
            raise RuntimeError("consistency check mutated world state")
        return {"world_version": self._version, "conflicts": conflicts, "count": len(conflicts)}

    def apply_operations(self, operations: List[Dict[str, Any]], *, expected_version: int) -> Dict[str, Any]:
        if expected_version != self._version:
            raise ValueError(f"world version conflict: expected {expected_version}, current {self._version}")
        candidate = KnowledgeGraph.from_dict(copy.deepcopy(self._kg.to_dict()))
        for operation in operations:
            self._apply_operation(candidate, operation)
        self._kg = candidate
        self._version += 1
        return {"world_version": self._version, "operations_applied": len(operations), "snapshot": self._kg.to_dict()}

    @staticmethod
    def _apply_operation(kg: KnowledgeGraph, operation: Dict[str, Any]) -> None:
        name = operation.get("operation")
        if name == "upsert_entity":
            kg.add_entity(
                operation["name"], operation["entity_type"],
                description=operation.get("description", ""),
                status=operation.get("status", {}),
            )
            return
        if name == "set_entity_status":
            if not kg.update_entity_state(operation["name"], operation.get("status", {})):
                raise ValueError("entity does not exist")
            return
        if name == "upsert_relation":
            kg.add_relation(operation["source"], operation["target"], operation["relation"], context=operation.get("context", ""), confidence=float(operation.get("confidence", 1.0)))
            return
        raise ValueError(f"unsupported world operation: {name}")
