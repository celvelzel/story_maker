"""Render a self-contained demo of the structured knowledge-graph view.

这个脚本离线运行，构造一个带全部实体类型和多个置信度等级的小世界，
然后渲染成自包含的 HTML 页面。页面可以直接双击在浏览器里打开，
不需要启动 Streamlit，也不需要网络。

    python scripts/demo/render_kg_demo.py
    python scripts/demo/render_kg_demo.py --out reports/kg_demo.html

用法说明：拖动底部时间轴可以回看任意回合；点节点打开详情卡；
点类型条可以隐藏某一类实体；悬停节点会高亮它的一跳邻居。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.knowledge_graph.graph import KnowledgeGraph
from src.knowledge_graph.visualizer import render_kg_html


def _entities() -> List[Tuple[str, str, str, Dict[str, Any], int, bool]]:
    """Return the demo world as (name, type, description, status, turn, player)."""
    return [
        ("林深", "person", "疲惫的年轻旅人，背着一把旧剑。此行的起点。",
         {"location": "边陲驿站", "mood": "疲惫"}, 0, True),
        ("霜语", "person", "林深的师姐，剑术传人，话不多。", {}, 1, False),
        ("老铁匠", "person", "守在熔炉边的矮人，打造了霜语长剑。", {}, 2, False),
        ("边陲驿站", "location", "风雪中的最后一处补给点，屋里有炉火。", {}, 0, False),
        ("北境森林", "location", "终年积雪的密林，据说夜里能听见敲击声。", {}, 0, False),
        ("熔炉谷", "location", "火山灰下的锻造谷地，热浪能扭曲人影。", {}, 2, False),
        ("霜语长剑", "item", "族中传承的寒铁长剑，剑脊刻着一行旧字。", {}, 1, True),
        ("旧皮甲", "item", "磨破了边的护具，勉强还能挡风。", {}, 3, False),
        ("铁匠护符", "item", "老铁匠临别时塞进你手里的护身符。", {}, 4, False),
        ("灰狼", "creature", "在雪原游荡的独狼，眼睛是琥珀色。", {}, 1, False),
        ("霜蛛", "creature", "结冰吐丝的巨蛛，丝线能挂住飞鸟。", {}, 5, False),
        ("雪崩", "event", "山脊崩塌，队伍被迫绕行三天。", {}, 2, False),
        ("熔炉之约", "event", "与老铁匠的约定：带回矿石，换一把新剑。", {}, 4, False),
    ]


def _relations() -> List[Tuple[str, str, str, str, int, float]]:
    """Return the demo world as (source, target, relation, context, turn, confidence)."""
    return [
        ("林深", "边陲驿站", "located_at", "在驿站落脚", 0, 0.9),
        ("边陲驿站", "北境森林", "located_at", "驿站向北即入森林", 0, 0.8),
        ("林深", "霜语长剑", "possesses", "", 1, 0.95),
        ("霜语", "霜语长剑", "possesses", "", 1, 0.7),
        ("林深", "霜语", "knows", "", 1, 0.85),
        ("霜语", "林深", "knows", "", 1, 0.8),
        ("灰狼", "林深", "enemy_of", "在林缘盯上了你", 1, 0.45),
        ("雪崩", "北境森林", "caused_by", "", 2, 0.7),
        ("林深", "熔炉谷", "located_at", "", 2, 0.6),
        ("老铁匠", "熔炉谷", "located_at", "", 2, 0.8),
        ("林深", "老铁匠", "knows", "", 2, 0.5),
        ("林深", "旧皮甲", "possesses", "", 3, 0.75),
        ("铁匠护符", "林深", "has_attribute", "贴身收着", 4, 0.65),
        ("熔炉之约", "老铁匠", "caused_by", "", 4, 0.6),
        ("霜蛛", "北境森林", "located_at", "", 5, 0.4),
        ("霜蛛", "灰狼", "enemy_of", "", 5, 0.35),
        ("林深", "雪崩", "knows", "", 2, 0.5),
    ]


def build_demo_graph() -> KnowledgeGraph:
    """Build the demo world as a knowledge graph."""
    graph = KnowledgeGraph()
    graph.set_turn(0)
    for name, entity_type, description, status, turn, player in _entities():
        graph.add_entity(
            name, entity_type, description=description, status=status,
            turn_id=turn, is_player_mentioned=player,
        )
    for source, target, relation, context, turn, confidence in _relations():
        graph.add_relation(
            source, target, relation, context=context, turn_id=turn, confidence=confidence,
        )
    return graph


def main() -> int:
    """Render the demo page and report where it was written."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="reports/kg_demo.html",
        help="where to write the demo page (default: reports/kg_demo.html)",
    )
    args = parser.parse_args()

    graph = build_demo_graph()
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    html_doc = render_kg_html(graph.graph, output_path=str(target))

    print(f"demo page: {target} ({len(html_doc) // 1024} KB)")
    print(f"entities:  {graph.num_nodes}")
    print(f"relations: {graph.num_edges}")
    print("open it in a browser: the page needs no server and no network")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
