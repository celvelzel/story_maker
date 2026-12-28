"""Tests for the structured knowledge-graph viewer."""

import json
import re

import pytest

from src.knowledge_graph import visualizer
from src.knowledge_graph.graph import KnowledgeGraph


def _payload(html_doc: str) -> dict:
    """Extract the viewer payload that was embedded in the HTML."""
    match = re.search(r"window\.kgPayload = (\{.*?\});", html_doc, re.S)
    assert match, "payload not found in rendered HTML"
    return json.loads(match.group(1))


@pytest.fixture
def kg() -> KnowledgeGraph:
    """A small world with every entity type and two confidence levels."""
    graph = KnowledgeGraph()
    graph.set_turn(0)
    graph.add_entity(
        "林深", "person", description="一个疲惫的旅人",
        status={"location": "边陲驿站"}, turn_id=0, is_player_mentioned=True,
    )
    graph.add_entity("北境森林", "location", description="终年积雪的密林", turn_id=0)
    graph.add_entity("霜语长剑", "item", description="族中传承的寒铁长剑", turn_id=1)
    graph.add_entity("灰狼", "creature", description="在雪原游荡的独狼", turn_id=1)
    graph.add_entity("雪崩", "event", description="山脊崩塌", turn_id=2)
    graph.add_relation("林深", "北境森林", "located_at", context="抵达森林边缘", turn_id=0, confidence=0.9)
    graph.add_relation("林深", "霜语长剑", "possesses", turn_id=1, confidence=0.95)
    graph.add_relation("灰狼", "林深", "enemy_of", turn_id=1, confidence=0.4)
    graph.add_relation("雪崩", "北境森林", "caused_by", turn_id=2, confidence=0.7)
    return graph


class TestPayload:
    """The visual contract: data in, visual semantics out."""

    def test_entity_type_drives_shape_and_colour(self, kg):
        nodes = {n["id"]: n for n in visualizer._build_payload(kg.graph)["nodes"]}
        assert nodes["林深"]["shape"] == "dot"
        assert nodes["北境森林"]["shape"] == "triangle"
        assert nodes["霜语长剑"]["shape"] == "diamond"
        assert nodes["灰狼"]["shape"] == "star"
        assert nodes["雪崩"]["shape"] == "square"
        assert nodes["林深"]["color"] == visualizer._TYPE_STYLE["person"]["color"]

    def test_importance_drives_size_and_tier(self, kg):
        nodes = {n["id"]: n for n in visualizer._build_payload(kg.graph)["nodes"]}
        hero = nodes["林深"]
        assert hero["tier"] == "core"
        assert hero["borderWidth"] == 3
        assert hero["shadow"] is True
        # 背景实体更小、描边更细、没有光晕
        background = nodes["雪崩"]
        assert background["tier"] in {"secondary", "background"}
        assert background["size"] <= hero["size"]
        assert background["borderWidth"] <= hero["borderWidth"]

    def test_relation_drives_edge_style(self, kg):
        edges = {e["relation"]: e for e in visualizer._build_payload(kg.graph)["edges"]}
        assert edges["located_at"]["color"] == visualizer._RELATION_STYLE["located_at"]["color"]
        assert edges["enemy_of"]["dashes"] is True
        assert edges["located_at"]["dashes"] is False
        assert edges["located_at"]["width"] > edges["enemy_of"]["width"]

    def test_relations_attached_to_both_endpoints(self, kg):
        nodes = {n["id"]: n for n in visualizer._build_payload(kg.graph)["nodes"]}
        hero_out = [r for r in nodes["林深"]["relations"] if r["direction"] == "out"]
        hero_in = [r for r in nodes["林深"]["relations"] if r["direction"] == "in"]
        assert {r["targetName"] for r in hero_out} == {"北境森林", "霜语长剑"}
        assert {r["targetName"] for r in hero_in} == {"灰狼"}

    def test_turn_range_covers_whole_world(self, kg):
        meta = visualizer._build_payload(kg.graph)["meta"]
        assert meta["turnMin"] == 0
        assert meta["turnMax"] == 2
        assert meta["nodeCount"] == 5
        assert meta["edgeCount"] == 4

    def test_unknown_entity_type_degrades_safely(self, kg):
        kg.add_entity("不明之物", "not_a_real_type", turn_id=3)
        nodes = {n["id"]: n for n in visualizer._build_payload(kg.graph)["nodes"]}
        assert nodes["不明之物"]["type"] == "unknown"
        assert nodes["不明之物"]["shape"] == visualizer._TYPE_STYLE["unknown"]["shape"]


class TestRenderedHtml:
    """The rendered page must work on its own, inside an iframe, offline."""

    def test_page_is_self_contained(self, kg):
        html_doc = visualizer.render_kg_html(kg.graph)
        assert "<!doctype html>" in html_doc.lower()
        # 没有外部脚本依赖：vis-network 运行时被内联进页面
        assert not re.search(r"<script[^>]+src=", html_doc)
        assert "vis.Network" in html_doc

    def test_payload_carries_entity_names(self, kg):
        payload = _payload(visualizer.render_kg_html(kg.graph))
        names = {n["name"] for n in payload["nodes"]}
        assert {"林深", "北境森林", "霜语长剑"} <= names

    def test_hostile_entity_name_is_escaped(self, kg):
        kg.add_entity("</script><script>alert(1)</script>", "item", turn_id=3)
        html_doc = visualizer.render_kg_html(kg.graph)
        assert "<script>alert(1)</script>" not in html_doc

    def test_output_path_is_written(self, kg, tmp_path):
        target = tmp_path / "kg.html"
        html_doc = visualizer.render_kg_html(kg.graph, output_path=str(target))
        assert target.exists()
        assert target.read_text(encoding="utf-8") == html_doc

    def test_empty_graph_still_renders(self):
        html_doc = visualizer.render_kg_html(KnowledgeGraph().graph)
        assert html_doc
        payload = _payload(html_doc)
        assert payload["meta"]["nodeCount"] == 0


class TestFallback:
    """Without the vis-network runtime the page must still carry the data."""

    def test_static_view_lists_entities_and_relations(self, kg, monkeypatch):
        monkeypatch.setattr(visualizer, "_vis_runtime", lambda: None)
        html_doc = visualizer.render_kg_html(kg.graph)
        assert "林深" in html_doc
        assert "located_at" in html_doc
        assert "<script" not in html_doc


class TestSidebarContract:
    """The sidebar only asks the engine for HTML; the page owns its layout."""

    def test_graph_render_html_is_the_visualiser_entry_point(self, kg):
        assert kg.render_html() == visualizer.render_kg_html(kg.graph)
