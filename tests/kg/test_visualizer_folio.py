"""Offline tests for the warm-paper world folio and grounded turn changes."""

import json
import re

import pytest

from src.knowledge_graph import visualizer
from src.knowledge_graph.graph import KnowledgeGraph


def _folio_payload(html_doc: str) -> dict:
    match = re.search(r"window\.kgPayload = (\{.*?\});", html_doc, re.S)
    assert match, "payload not found in rendered HTML"
    return json.loads(match.group(1))


@pytest.fixture
def folio_kg() -> KnowledgeGraph:
    graph = KnowledgeGraph()
    graph.set_turn(0)
    graph.add_entity(
        "林深", "person", description="一个疲惫的旅人",
        status={"location": "边陲驿站"}, turn_id=0, is_player_mentioned=True,
    )
    graph.add_entity("北境森林", "location", description="终年积雪的密林", turn_id=0)
    graph.add_relation(
        "林深", "北境森林", "located_at", context="抵达森林边缘",
        turn_id=0, confidence=0.9,
    )
    graph.add_entity("霜语长剑", "item", description="族中传承的寒铁长剑", turn_id=1)
    graph.add_entity("灰狼", "creature", description="在雪原游荡的独狼", turn_id=1)
    graph.add_relation("林深", "霜语长剑", "possesses", turn_id=1, confidence=0.95)
    graph.add_relation("灰狼", "林深", "enemy_of", turn_id=1, confidence=0.4)
    graph.add_entity("雪崩", "event", description="山脊崩塌", turn_id=2)
    graph.add_relation("雪崩", "北境森林", "caused_by", turn_id=2, confidence=0.7)
    graph.add_entity(
        "林深", "person", status={"location": "密林入口"},
        turn_id=2, is_player_mentioned=True,
    )
    graph.add_relation("林深", "北境森林", "located_at", turn_id=2, confidence=0.9)
    return graph


class TestGroundedTurnChanges:
    def test_timeline_includes_quiet_turns_after_last_update(self, folio_kg):
        folio_kg.set_turn(4)
        meta = _folio_payload(folio_kg.render_html())["meta"]
        assert meta["turnMax"] == 4
        for turn in (3, 4):
            assert meta["turnChanges"][str(turn)] == visualizer._empty_turn_record(turn)

    def test_turn_changes_group_recorded_fields(self, folio_kg):
        changes = visualizer._build_payload(folio_kg.graph)["meta"]["turnChanges"]
        assert [item["name"] for item in changes["0"]["newEntities"]] == ["林深", "北境森林"]
        assert [item["relation"] for item in changes["0"]["newRelations"]] == ["located_at"]
        assert [item["name"] for item in changes["1"]["newEntities"]] == ["霜语长剑", "灰狼"]
        assert {item["relation"] for item in changes["1"]["newRelations"]} == {
            "possesses", "enemy_of",
        }
        turn_two = changes["2"]
        assert [item["name"] for item in turn_two["newEntities"]] == ["雪崩"]
        assert [item["relation"] for item in turn_two["newRelations"]] == ["caused_by"]
        assert turn_two["stateChanges"] == [
            {
                "id": "林深",
                "name": "林深",
                "changes": {"location": "边陲驿站→密林入口"},
            }
        ]
        assert [item["relation"] for item in turn_two["confirmedRelations"]] == ["located_at"]
        assert [item["name"] for item in turn_two["lastMentioned"]] == ["林深"]

    def test_empty_turn_stays_empty_and_never_invents_changes(self):
        graph = KnowledgeGraph()
        graph.set_turn(0)
        graph.add_entity("旅人", "person", turn_id=0)
        graph.add_entity("旅人", "person", turn_id=3, is_player_mentioned=True)
        payload = visualizer._build_payload(graph.graph)
        changes = payload["meta"]["turnChanges"]
        assert payload["meta"]["turnMax"] == 3
        for empty_turn in ("1", "2"):
            record = changes[empty_turn]
            assert record["newEntities"] == []
            assert record["newRelations"] == []
            assert record["stateChanges"] == []
            assert record["confirmedRelations"] == []
            assert record["lastMentioned"] == []
        assert changes["3"]["newEntities"] == []
        assert changes["3"]["lastMentioned"][0]["name"] == "旅人"

    def test_every_turn_change_matches_a_recorded_graph_field(self, folio_kg):
        payload = visualizer._build_payload(folio_kg.graph)
        nodes = {node["id"]: node for node in payload["nodes"]}
        edges = {edge["id"]: edge for edge in payload["edges"]}
        for turn_key, record in payload["meta"]["turnChanges"].items():
            turn = int(turn_key)
            for item in record["newEntities"]:
                assert nodes[item["id"]]["createdTurn"] == turn
            for item in record["newRelations"]:
                assert edges[item["id"]]["createdTurn"] == turn
            for item in record["confirmedRelations"]:
                edge = edges[item["id"]]
                assert edge["lastConfirmedTurn"] == turn
                assert edge["lastConfirmedTurn"] > edge["createdTurn"]
            for item in record["lastMentioned"]:
                node = nodes[item["id"]]
                assert node["lastTurn"] == turn
                assert node["lastTurn"] > node["createdTurn"]
            for item in record["stateChanges"]:
                node = nodes[item["id"]]
                matching = [
                    entry for entry in node["statusHistory"] if entry["turn"] == turn
                ]
                assert item["changes"] in [entry["changes"] for entry in matching]

    def test_status_history_is_exposed_on_nodes(self, folio_kg):
        nodes = {node["name"]: node for node in visualizer._build_payload(folio_kg.graph)["nodes"]}
        assert nodes["林深"]["statusHistory"] == [
            {"turn": 2, "changes": {"location": "边陲驿站→密林入口"}}
        ]

    def test_edge_carries_last_confirmed_turn(self, folio_kg):
        edges = {
            (edge["from"], edge["to"], edge["relation"]): edge
            for edge in visualizer._build_payload(folio_kg.graph)["edges"]
        }
        located = edges[("林深", "北境森林", "located_at")]
        assert located["createdTurn"] == 0
        assert located["lastConfirmedTurn"] == 2


class TestFolioTemplate:
    def test_template_uses_folio_palette_and_has_no_external_assets(self, folio_kg):
        html_doc = visualizer.render_kg_html(folio_kg.graph)
        for token in ("#FAF8F1", "#103F34", "#AD3925", "#172F29", "世界谱系", "回合谱系"):
            assert token in html_doc
        assert "@import" not in html_doc
        assert not re.search(r"<script[^>]+src=", html_doc)
        assert not re.search(r"<link[^>]+stylesheet", html_doc)

    def test_timeline_detail_and_change_controls_exist(self, folio_kg):
        html_doc = visualizer.render_kg_html(folio_kg.graph)
        for element_id in (
            "kgv-turns",
            "kgv-changes",
            "kgv-turn",
            "kgv-turn-label",
            "kgv-turn-summary",
            "kgv-btn-latest",
            "kgv-detail",
            "kgv-search",
        ):
            assert f'id="{element_id}"' in html_doc
        # Every getElementById() lookup in the viewer script must match markup.
        script = html_doc.split("window.kgPayload =", 1)[1]
        looked_up = set(re.findall(r"getElementById\('([^']+)'\)", script))
        assert looked_up
        for element_id in looked_up:
            assert f'id="{element_id}"' in html_doc, element_id

    def test_narrow_layout_keeps_timeline_scrollable_and_text_wrapping(self, folio_kg):
        html_doc = visualizer.render_kg_html(folio_kg.graph)
        assert "@media (max-width: 420px)" in html_doc
        assert "overflow-x: auto" in html_doc
        assert "flex-wrap: wrap" in html_doc
        assert "overflow-wrap: anywhere" in html_doc
        assert ".kgv-turn {" in html_doc
        # The timeline and relation rows must not be clipped with ellipsis.
        timeline_css = html_doc.split(".kgv-turns {", 1)[1].split("}", 1)[0]
        assert "text-overflow: ellipsis" not in timeline_css
        assert "overflow: hidden" not in timeline_css
        rel_css = html_doc.split(".kgd-rel-name {", 1)[1].split("}", 1)[0]
        assert "text-overflow: ellipsis" not in rel_css
        assert "white-space: nowrap" not in rel_css

    def test_grounded_change_copy_is_present(self, folio_kg):
        html_doc = visualizer.render_kg_html(folio_kg.graph)
        assert "本回合新增实体" in html_doc
        assert "本回合新增关系" in html_doc
        assert "本回合状态变化" in html_doc
        assert "没有记录到新增实体、关系或状态变化" in html_doc
        assert "仅来自图谱已记录字段" in html_doc

    def test_hostile_names_stay_escaped_in_payload(self):
        graph = KnowledgeGraph()
        graph.add_entity(
            "</script><script>alert(1)</script>", "item",
            status={"note": "</script><b>x</b>"}, turn_id=1,
        )
        html_doc = visualizer.render_kg_html(graph.graph)
        assert "<script>alert(1)</script>" not in html_doc
        assert "</script><b>x</b>" not in html_doc
        payload = _folio_payload(html_doc)
        assert payload["meta"]["turnChanges"]["1"]["newEntities"][0]["name"].startswith("</script>")


class TestStaticFolioFallback:
    def test_static_folio_keeps_changes_and_relations_without_scripts(self, folio_kg, monkeypatch):
        monkeypatch.setattr(visualizer, "_vis_runtime", lambda: None)
        html_doc = visualizer.render_kg_html(folio_kg.graph)
        assert "<script" not in html_doc
        assert "世界谱系" in html_doc
        assert "回合变化" in html_doc
        assert "边陲驿站→密林入口" in html_doc
        assert "再次确认" in html_doc
        assert "located_at" in html_doc
        assert "#FAF8F1" in html_doc

    def test_static_folio_renders_empty_change_state(self, monkeypatch):
        monkeypatch.setattr(visualizer, "_vis_runtime", lambda: None)
        html_doc = visualizer.render_kg_html(KnowledgeGraph().graph)
        assert "<p class='kgs-empty'>图谱里还没有记录到回合变化。</p>" in html_doc

    def test_empty_graph_renders_empty_folio(self):
        html_doc = visualizer.render_kg_html(KnowledgeGraph().graph)
        payload = _folio_payload(html_doc)
        assert payload["meta"]["nodeCount"] == 0
        assert payload["meta"]["turnChanges"]["0"]["newEntities"] == []
        assert "还没有记录到实体" in html_doc
