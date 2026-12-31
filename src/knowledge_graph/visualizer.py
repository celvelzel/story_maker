"""Structured knowledge-graph viewer.

知识图谱结构化展示模块：把 ``nx.MultiDiGraph`` 渲染成自包含的交互式 HTML 视图。

视觉语义 → 数据语义的映射
--------------------------
==============  ======================  ========================================
视觉通道         数据来源                 表达的含义
==============  ======================  ========================================
颜色 + 形状      ``entity_type``          区分人物 / 地点 / 物品 / 生物 / 事件
节点大小        ``importance_score``      重要性越高，节点越大
描边 + 光晕      重要性分级                核心实体描边更重，背景实体描边更细
边的颜色        ``relation``              按关系语义分组
线的粗细 / 虚实  ``confidence``            高置信度更粗，低置信度用虚线
时间轴          ``created_turn``          回看某个回合之前的世界
朱红描边        ``created_turn``          标出当前回看回合新增的实体
回合变化        ``created_turn`` /        按已记录字段列出新增、状态变化与再次确认
                ``last_mentioned_turn`` /
                ``last_confirmed_turn`` /
                ``status_history``
==============  ======================  ========================================

运行时依赖
----------
vis-network 运行时从已安装的 ``pyvis`` 包中读取并内联进 HTML，
所以生成的页面在离线环境、内嵌 iframe 里都能直接打开，不依赖 CDN。
页面视觉模板位于 ``visualizer_templates.py``，同样全部内联、无外部字体请求。
"""
from __future__ import annotations

import html
import json
import logging
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from .visualizer_templates import _STATIC_CSS, _TEMPLATE, _VIEWER_JS

logger = logging.getLogger(__name__)

# ── palette ────────────────────────────────────────────────────────────

_BACKGROUND = "#FAF8F1"
_INK = "#172F29"

# 实体类型 → 颜色 / 形状 / 中文名。颜色和形状双编码，色觉障碍下也能区分。
# 所有颜色均为暖白纸面上的深色墨色，保证文字对比度与离线可读性。
_TYPE_STYLE: Dict[str, Dict[str, str]] = {
    "person":   {"color": "#1F5C4D", "shape": "dot",      "label": "人物"},
    "location": {"color": "#4F6B32", "shape": "triangle", "label": "地点"},
    "item":     {"color": "#8A5E14", "shape": "diamond",  "label": "物品"},
    "creature": {"color": "#8E3B5C", "shape": "star",     "label": "生物"},
    "event":    {"color": "#5A4A8A", "shape": "square",   "label": "事件"},
    "unknown":  {"color": "#606A63", "shape": "triangleDown", "label": "未知"},
}

# 关系类型 → 颜色 / 中文名。关系色与实体色刻意错开，避免和节点撞色。
_RELATION_STYLE: Dict[str, Dict[str, str]] = {
    "located_at":    {"color": "#3E6B57", "label": "位于"},
    "possesses":     {"color": "#8A6418", "label": "拥有"},
    "ally_of":       {"color": "#2F6A7A", "label": "同盟"},
    "enemy_of":      {"color": "#AD3925", "label": "敌对"},
    "knows":         {"color": "#3F6E68", "label": "认识"},
    "part_of":       {"color": "#65528C", "label": "属于"},
    "caused_by":     {"color": "#A4541F", "label": "由此引发"},
    "causes":        {"color": "#A4541F", "label": "引发"},
    "has_attribute": {"color": "#636B64", "label": "具有属性"},
    "prevents":      {"color": "#8E3B5C", "label": "阻止"},
    "enables":       {"color": "#4D7340", "label": "使可能"},
    "follows":       {"color": "#3B5E84", "label": "跟随"},
    "related_to":    {"color": "#636B64", "label": "相关"},
}

_DEFAULT_TYPE = "unknown"
_DEFAULT_RELATION = "related_to"

# 重要性分级阈值：核心 / 次要 / 背景
_TIER_CORE = 0.66
_TIER_SECONDARY = 0.40


def _type_style(entity_type: str) -> Dict[str, str]:
    """Return the style entry for an entity type, falling back to ``unknown``."""
    return _TYPE_STYLE.get(entity_type, _TYPE_STYLE[_DEFAULT_TYPE])


def _relation_style(relation: str) -> Dict[str, str]:
    """Return the style entry for a relation type, falling back to ``related_to``."""
    return _RELATION_STYLE.get(relation, _RELATION_STYLE[_DEFAULT_RELATION])


def _clamp(v: int) -> int:
    """Clamp a value into the [0, 255] range."""
    return max(0, min(255, v))


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """Convert a hex colour into an RGB triple."""
    c = hex_color.strip().lstrip("#")
    if len(c) != 6:
        return (96, 106, 99)
    try:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    except ValueError:
        return (96, 106, 99)


def _mix(color: Tuple[int, int, int], toward: Tuple[int, int, int], amount: float) -> Tuple[int, int, int]:
    """Blend a colour towards a target colour."""
    return (
        _clamp(int(color[0] + (toward[0] - color[0]) * amount)),
        _clamp(int(color[1] + (toward[1] - color[1]) * amount)),
        _clamp(int(color[2] + (toward[2] - color[2]) * amount)),
    )


def _rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """Convert an RGB triple back into a hex colour."""
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _tier(importance: float) -> str:
    """Bucket an importance score into a named tier."""
    if importance >= _TIER_CORE:
        return "core"
    if importance >= _TIER_SECONDARY:
        return "secondary"
    return "background"


def _tier_label(tier: str) -> str:
    """Chinese label for an importance tier."""
    return {"core": "核心", "secondary": "次要", "background": "背景"}.get(tier, "背景")


def _shorten(text: str, limit: int = 16) -> str:
    """Shorten a label for canvas display."""
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _esc(text: Any) -> str:
    """Escape a value for safe HTML embedding."""
    return html.escape(str(text if text is not None else ""), quote=True)


def _node_tooltip(name: str, style: Dict[str, str], importance: float, tier: str,
                  description: str, status: Dict[str, Any], mentions: int,
                  player_mentions: int, created_turn: int, last_turn: int,
                  degree: int, emotion: str) -> str:
    """Build the hover card for a node."""
    rows = [
        f"<div class='kgt-row'><span>重要性</span><b>{importance:.2f} · {_tier_label(tier)}</b></div>",
        f"<div class='kgt-row'><span>提及</span><b>{mentions} 次（玩家 {player_mentions} 次）</b></div>",
        f"<div class='kgt-row'><span>关系</span><b>{degree} 条</b></div>",
        f"<div class='kgt-row'><span>回合</span><b>T{created_turn} → T{last_turn}</b></div>",
    ]
    if description:
        rows.append(f"<div class='kgt-desc'>{_esc(description)}</div>")
    if status:
        items = "".join(
            f"<div class='kgt-row'><span>{_esc(k)}</span><b>{_esc(v)}</b></div>"
            for k, v in list(status.items())[:6]
        )
        rows.append(f"<div class='kgt-status'>{items}</div>")
    if emotion:
        rows.append(f"<div class='kgt-row'><span>情绪</span><b>{_esc(emotion)}</b></div>")
    return (
        "<div class='kgt'>"
        f"<div class='kgt-title'>{_esc(name)}</div>"
        f"<div class='kgt-type'><i style='background:{style['color']}'></i>{_esc(style['label'])}</div>"
        + "".join(rows)
        + "</div>"
    )


def _edge_tooltip(relation: str, style: Dict[str, str], confidence: float,
                   created_turn: int, context: str,
                   last_confirmed_turn: Optional[int] = None) -> str:
    """Build the hover card for an edge."""
    rows = [
        f"<div class='kgt-row'><span>置信度</span><b>{confidence:.2f}</b></div>",
        f"<div class='kgt-row'><span>建立回合</span><b>T{created_turn}</b></div>",
    ]
    if last_confirmed_turn is not None and last_confirmed_turn > created_turn:
        rows.append(
            f"<div class='kgt-row'><span>最近确认</span><b>T{last_confirmed_turn}</b></div>"
        )
    if context:
        rows.append(f"<div class='kgt-desc'>{_esc(context)}</div>")
    return (
        "<div class='kgt'>"
        f"<div class='kgt-title'>{_esc(relation)} · {_esc(style['label'])}</div>"
        + "".join(rows)
        + "</div>"
    )


def _count_relations(edges: List[Dict[str, Any]]) -> Dict[str, int]:
    """Count how many edges each relation type carries."""
    counts: Dict[str, int] = {}
    for edge in edges:
        counts[edge["relation"]] = counts.get(edge["relation"], 0) + 1
    return counts


def _empty_turn_record(turn: int) -> Dict[str, Any]:
    """Return an empty, grounded change record for one turn."""
    return {
        "turn": turn,
        "newEntities": [],
        "newRelations": [],
        "stateChanges": [],
        "confirmedRelations": [],
        "lastMentioned": [],
    }


def _build_turn_changes(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    turn_min: int,
    turn_max: int,
) -> Dict[str, Dict[str, Any]]:
    """Group recorded world changes by turn.

    Every entry comes from a recorded graph field: ``createdTurn`` for nodes
    and edges, ``lastTurn`` for the latest mention, ``lastConfirmedTurn`` for
    re-confirmed relations, and ``statusHistory`` for status changes.  Turns
    without records stay empty so the viewer never invents additions.
    """
    records: Dict[int, Dict[str, Any]] = {
        turn: _empty_turn_record(turn) for turn in range(turn_min, turn_max + 1)
    }

    def bucket(turn: int) -> Dict[str, Any]:
        if turn not in records:
            records[turn] = _empty_turn_record(turn)
        return records[turn]

    for node in nodes:
        created = int(node["createdTurn"])
        bucket(created)["newEntities"].append(
            {
                "id": node["id"],
                "name": node["name"],
                "type": node["type"],
                "typeLabel": node["typeLabel"],
            }
        )
        last_turn = int(node["lastTurn"])
        if last_turn > created:
            bucket(last_turn)["lastMentioned"].append(
                {
                    "id": node["id"],
                    "name": node["name"],
                    "typeLabel": node["typeLabel"],
                }
            )
        for entry in node.get("statusHistory", []):
            bucket(int(entry["turn"]))["stateChanges"].append(
                {
                    "id": node["id"],
                    "name": node["name"],
                    "changes": entry["changes"],
                }
            )

    for edge in edges:
        created = int(edge["createdTurn"])
        relation_record = {
            "id": edge["id"],
            "from": edge["from"],
            "to": edge["to"],
            "fromName": edge["fromName"],
            "toName": edge["toName"],
            "relation": edge["relation"],
            "relationLabel": edge["relationLabel"],
            "confidence": edge["confidence"],
        }
        bucket(created)["newRelations"].append(dict(relation_record))
        confirmed = int(edge.get("lastConfirmedTurn", created))
        if confirmed > created:
            bucket(confirmed)["confirmedRelations"].append(dict(relation_record))

    return {str(turn): records[turn] for turn in sorted(records)}


def _build_payload(graph: nx.MultiDiGraph, *, current_turn: int = 0) -> Dict[str, Any]:
    """Turn a knowledge graph into the data contract the viewer renders."""
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    type_counts: Dict[str, int] = {}

    raw_nodes: Dict[str, Dict[str, str]] = {}
    for key, data in graph.nodes(data=True):
        entity_type = str(data.get("entity_type") or _DEFAULT_TYPE)
        if entity_type not in _TYPE_STYLE:
            entity_type = _DEFAULT_TYPE
        style = _type_style(entity_type)
        name = str(data.get("name") or key)
        importance = float(data.get("importance_score", 0.0) or 0.0)
        importance = max(0.0, min(1.0, importance))
        tier = _tier(importance)
        mentions = int(data.get("mention_count", 0) or 0)
        player_mentions = int(data.get("player_mention_count", 0) or 0)
        created_turn = int(data.get("created_turn", 0) or 0)
        last_turn = int(data.get("last_mentioned_turn", created_turn) or created_turn)
        degree = int(graph.degree(key))
        status = data.get("status") if isinstance(data.get("status"), dict) else {}
        emotion = str(data.get("last_emotion") or "")
        description = str(data.get("description") or "")
        status_history: List[Dict[str, Any]] = []
        raw_status_history = data.get("status_history")
        if isinstance(raw_status_history, list):
            for entry in raw_status_history:
                if not isinstance(entry, dict):
                    continue
                raw_changes = entry.get("changes")
                if not isinstance(raw_changes, dict) or not raw_changes:
                    continue
                try:
                    entry_turn = int(entry.get("turn", 0) or 0)
                except (TypeError, ValueError):
                    entry_turn = 0
                status_history.append(
                    {
                        "turn": entry_turn,
                        "changes": {str(k): str(v) for k, v in raw_changes.items()},
                    }
                )

        base = _hex_to_rgb(style["color"])
        dim = _rgb_to_hex(_mix(base, _hex_to_rgb(_BACKGROUND), 0.78))
        if tier == "core":
            border = _rgb_to_hex(_mix(base, _hex_to_rgb(_INK), 0.38))
            border_width = 3
            shadow = True
        elif tier == "secondary":
            border = _rgb_to_hex(_mix(base, _hex_to_rgb(_INK), 0.22))
            border_width = 2
            shadow = False
        else:
            border = _rgb_to_hex(_mix(base, _hex_to_rgb(_INK), 0.10))
            border_width = 1
            shadow = False

        raw_nodes[key] = {"name": name, "type": entity_type}
        type_counts[entity_type] = type_counts.get(entity_type, 0) + 1
        nodes.append({
            "id": key,
            "name": name,
            "label": _shorten(name),
            "type": entity_type,
            "typeLabel": style["label"],
            "shape": style["shape"],
            "color": style["color"],
            "dimColor": dim,
            "size": round(16 + 16 * importance + min(8, degree * 1.5), 1),
            "fontSize": round(11 + 4 * importance),
            "borderColor": border,
            "borderWidth": border_width,
            "shadow": shadow,
            "importance": round(importance, 3),
            "tier": tier,
            "tierLabel": _tier_label(tier),
            "mentions": mentions,
            "playerMentions": player_mentions,
            "createdTurn": created_turn,
            "lastTurn": last_turn,
            "degree": degree,
            "description": description,
            "status": {str(k): str(v) for k, v in status.items()},
            "statusHistory": status_history,
            "emotion": emotion,
            "tooltip": _node_tooltip(
                name, style, importance, tier, description, status, mentions,
                player_mentions, created_turn, last_turn, degree, emotion,
            ),
            "relations": [],
        })

    adjacency: Dict[str, List[Dict[str, Any]]] = {n["id"]: [] for n in nodes}
    for index, (src, tgt, data) in enumerate(graph.edges(data=True)):
        relation = str(data.get("relation") or _DEFAULT_RELATION)
        style = _relation_style(relation)
        confidence = float(data.get("confidence", 1.0) or 0.0)
        confidence = max(0.0, min(1.0, confidence))
        created_turn = int(data.get("created_turn", 0) or 0)
        last_confirmed_turn = int(data.get("last_confirmed_turn", created_turn) or created_turn)
        context = str(data.get("context") or "")
        source = raw_nodes.get(src, {"name": src, "type": _DEFAULT_TYPE})
        target = raw_nodes.get(tgt, {"name": tgt, "type": _DEFAULT_TYPE})
        edges.append({
            "id": f"e{index}",
            "from": src,
            "to": tgt,
            "fromName": source["name"],
            "toName": target["name"],
            "relation": relation,
            "relationLabel": style["label"],
            "color": style["color"],
            "width": round(1.0 + confidence * 2.2, 2),
            "dashes": confidence < 0.5,
            "confidence": round(confidence, 3),
            "createdTurn": created_turn,
            "lastConfirmedTurn": last_confirmed_turn,
            "context": context,
            "tooltip": _edge_tooltip(
                relation, style, confidence, created_turn, context, last_confirmed_turn
            ),
        })

        if src in adjacency:
            adjacency[src].append({
                "direction": "out",
                "relation": relation,
                "relationLabel": style["label"],
                "targetId": tgt,
                "targetName": target["name"],
                "targetType": target["type"],
                "confidence": round(confidence, 3),
                "turn": created_turn,
            })
        if tgt in adjacency:
            adjacency[tgt].append({
                "direction": "in",
                "relation": relation,
                "relationLabel": style["label"],
                "targetId": src,
                "targetName": source["name"],
                "targetType": source["type"],
                "confidence": round(confidence, 3),
                "turn": created_turn,
            })

    for node in nodes:
        node["relations"] = adjacency.get(node["id"], [])

    turn_values = [0, max(0, int(current_turn))]
    for node in nodes:
        turn_values.append(node["createdTurn"])
        turn_values.append(node["lastTurn"])
        for entry in node["statusHistory"]:
            turn_values.append(entry["turn"])
    for edge in edges:
        turn_values.append(edge["createdTurn"])
        turn_values.append(edge["lastConfirmedTurn"])

    type_list = [
        {"type": etype, "label": _type_style(etype)["label"], "count": count}
        for etype, count in sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    relation_list = [
        {"relation": relation, "label": _relation_style(relation)["label"], "count": count}
        for relation, count in sorted(_count_relations(edges).items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    turn_min = min(turn_values)
    turn_max = max(turn_values)

    return {
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "nodeCount": len(nodes),
            "edgeCount": len(edges),
            "typeCount": len(type_list),
            "turnMin": turn_min,
            "turnMax": turn_max,
            "types": type_list,
            "relations": relation_list,
            "turnChanges": _build_turn_changes(nodes, edges, turn_min, turn_max),
        },
        "typeStyles": _TYPE_STYLE,
        "relationStyles": _RELATION_STYLE,
    }


@lru_cache(maxsize=1)
def _vis_runtime() -> Optional[str]:
    """Return the vis-network runtime source bundled with pyvis.

    返回 pyvis 自带的 vis-network 运行时源码；找不到时返回 ``None``，
    调用方降级到静态 HTML。
    """
    try:
        import pyvis  # type: ignore[import-untyped]
    except ImportError:
        logger.warning("[KG][visualizer] pyvis not installed — falling back to static HTML")
        return None

    lib_dir = os.path.join(os.path.dirname(os.path.abspath(pyvis.__file__)), "lib")
    candidates = []
    if os.path.isdir(lib_dir):
        for name in os.listdir(lib_dir):
            if name.startswith("vis-"):
                candidates.append(os.path.join(lib_dir, name, "vis-network.min.js"))
    if not candidates:
        logger.warning("[KG][visualizer] vis-network runtime not found — falling back to static HTML")
        return None

    def _version(path: str) -> Tuple[int, ...]:
        folder = os.path.basename(os.path.dirname(path))
        digits = "".join(ch for ch in folder if ch.isdigit() or ch == ".")
        try:
            return tuple(int(part) for part in digits.split(".") if part)
        except ValueError:
            return (0,)

    for path in sorted(candidates, key=_version, reverse=True):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return fh.read()
        except OSError:
            continue

    logger.warning("[KG][visualizer] vis-network runtime unreadable — falling back to static HTML")
    return None


def render_kg_html(
    graph: nx.MultiDiGraph, output_path: str = "", *, current_turn: int = 0
) -> str:
    """Render the knowledge graph as a self-contained interactive HTML page.

    把知识图谱渲染成自包含的交互式 HTML 页面。

    参数:
        graph: NetworkX MultiDiGraph 知识图谱对象
        output_path: 可选。给出时把 HTML 写入该文件。
        current_turn: 即使最近几回合没有图谱更新，也让时间轴延伸到当前回合。

    返回:
        str: HTML 文档字符串

    降级机制:
        vis-network 运行时不可用时，返回静态的结构化 HTML（分组清单 + 关系表 + 回合变化）。
    """
    try:
        payload = _build_payload(graph, current_turn=current_turn)
    except Exception:
        logger.exception("[KG][render_kg_html] failed to build payload")
        return _fallback_html(graph)

    runtime = _vis_runtime()
    html_doc = _render_viewer(payload, runtime) if runtime else _render_static(payload)

    if output_path:
        try:
            with open(output_path, "w", encoding="utf-8") as fh:
                fh.write(html_doc)
        except OSError:
            logger.exception("[KG][render_kg_html] failed to write %s", output_path)
    return html_doc


def _render_viewer(payload: Dict[str, Any], runtime: str) -> str:
    """Render the interactive viewer (canvas + panels + controls)."""
    data = json.dumps(payload, ensure_ascii=False)
    # 防止实体名里的 "</script>" 提前关闭脚本块
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return (
        _TEMPLATE
        .replace("__VIS_RUNTIME__", runtime)
        .replace("__KG_PAYLOAD_JSON__", data)
        .replace("__VIEWER_JS__", _VIEWER_JS)
    )


def _render_static(payload: Dict[str, Any]) -> str:
    """Render a static, script-free view of the graph.

    没有 vis-network 运行时时的降级方案：按实体类型分组列出实体，
    并附上完整的关系表与已记录的回合变化，信息不丢，只是不再可交互。
    """
    meta = payload["meta"]
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for node in payload["nodes"]:
        by_type.setdefault(node["type"], []).append(node)

    sections = []
    for type_entry in meta["types"]:
        entries = by_type.get(type_entry["type"], [])
        if not entries:
            continue
        style = _type_style(type_entry["type"])
        cards = []
        for node in sorted(entries, key=lambda n: -n["importance"]):
            history_html = ""
            if node.get("statusHistory"):
                items = "".join(
                    "<li><span>T%d</span>%s</li>"
                    % (
                        entry["turn"],
                        "；".join(
                            f"{_esc(key)}：{_esc(value)}"
                            for key, value in entry["changes"].items()
                        ),
                    )
                    for entry in node["statusHistory"]
                )
                history_html = f"<ul class='kgs-history'>{items}</ul>"
            cards.append(
                "<li class='kgs-card'>"
                f"<span class='kgs-name'><i class='kgs-shape' data-shape='{_esc(node['shape'])}' "
                f"style='background:{style['color']}'></i>{_esc(node['name'])}</span>"
                f"<span class='kgs-meta'>重要性 {node['importance']:.2f} · 提及 {node['mentions']} · "
                f"T{node['createdTurn']}→T{node['lastTurn']}</span>"
                f"<span class='kgs-desc'>{_esc(node['description'])}</span>"
                f"{history_html}"
                "</li>"
            )
        sections.append(
            "<section class='kgs-section'>"
            f"<h3><i class='kgs-shape' data-shape='{_esc(style['shape'])}' "
            f"style='background:{style['color']}'></i>{_esc(style['label'])} "
            f"<span class='kgs-count'>{len(entries)}</span></h3>"
            f"<ul class='kgs-list'>{''.join(cards)}</ul>"
            "</section>"
        )

    change_sections = []
    for turn_key in sorted(meta.get("turnChanges", {}), key=lambda key: int(key)):
        record = meta["turnChanges"][turn_key]
        lines: List[str] = []
        for item in record.get("newEntities", []):
            lines.append(
                f"<li><span class='kgs-change-tag is-new'>新增实体</span>{_esc(item['name'])}"
                f"<span class='kgs-change-type'>{_esc(item['typeLabel'])}</span></li>"
            )
        for item in record.get("newRelations", []):
            lines.append(
                "<li><span class='kgs-change-tag is-rel'>新增关系</span>"
                f"{_esc(item['fromName'])} —[{_esc(item['relationLabel'])}]→ {_esc(item['toName'])}</li>"
            )
        for item in record.get("stateChanges", []):
            pairs = "；".join(
                f"{_esc(key)}：{_esc(value)}"
                for key, value in item.get("changes", {}).items()
            )
            lines.append(
                f"<li><span class='kgs-change-tag is-state'>状态变化</span>"
                f"{_esc(item['name'])}：{pairs}</li>"
            )
        for item in record.get("confirmedRelations", []):
            lines.append(
                "<li><span class='kgs-change-tag is-confirm'>再次确认</span>"
                f"{_esc(item['fromName'])} —[{_esc(item['relationLabel'])}]→ {_esc(item['toName'])}</li>"
            )
        for item in record.get("lastMentioned", []):
            lines.append(
                f"<li><span class='kgs-change-tag is-mention'>最近提及</span>{_esc(item['name'])}</li>"
            )
        if lines:
            change_sections.append(
                f"<div class='kgs-turn'><h4>T{turn_key}</h4><ul>{''.join(lines)}</ul></div>"
            )

    rows = "".join(
        "<tr>"
        f"<td>{_esc(edge['fromName'])}</td>"
        f"<td style='color:{edge['color']}'>{_esc(edge['relationLabel'])} "
        f"<span class='kgs-rel-code'>{_esc(edge['relation'])}</span></td>"
        f"<td>{_esc(edge['toName'])}</td>"
        f"<td>{edge['confidence']:.2f}</td>"
        f"<td>T{edge['createdTurn']}</td>"
        "</tr>"
        for edge in payload["edges"]
    )

    body = "".join(sections) or "<p class='kgs-empty'>还没有记录到实体——先在故事里行动，世界才会生长。</p>"
    changes_html = "".join(change_sections) or (
        "<p class='kgs-empty'>图谱里还没有记录到回合变化。</p>"
    )
    changes_block = (
        "<section class='kgs-section'><h3>回合变化<span class='kgs-count'>已记录</span></h3>"
        f"{changes_html}"
        "</section>"
    )
    table = (
        "<section class='kgs-section'><h3>关系"
        f"<span class='kgs-count'>{meta['edgeCount']}</span></h3>"
        "<div class='kgs-table-wrap'><table class='kgs-table'><thead><tr>"
        "<th>起点</th><th>关系</th><th>终点</th><th>置信度</th><th>建立回合</th>"
        f"</tr></thead><tbody>{rows}</tbody></table></div></section>"
    )
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>世界谱系 · StoryWeaver</title>"
        f"<style>{_STATIC_CSS}</style></head><body><div class='kgs'>"
        "<div class='kgs-head'><h1>世界谱系</h1>"
        "<p>已记录的世界状态与回合变化</p>"
        f"<span class='kgs-chip'>{meta['nodeCount']} 实体 · {meta['edgeCount']} 关系 · "
        f"T{meta['turnMin']}–T{meta['turnMax']}</span></div>"
        f"{changes_block}{body}{table}</div></body></html>"
    )


def _fallback_html(graph: nx.MultiDiGraph) -> str:
    """Last-resort fallback: a structured static view of the graph."""
    try:
        payload = _build_payload(graph)
    except Exception:
        logger.exception("[KG][_fallback_html] payload build failed")
        return (
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<title>世界谱系 · StoryWeaver</title>"
            f"<style>{_STATIC_CSS}</style></head><body><div class='kgs'>"
            "<div class='kgs-head'><h1>世界谱系</h1></div>"
            "<p class='kgs-empty'>世界谱系暂时无法渲染。请刷新页面，或在下一回合后重试。</p>"
            "</div></body></html>"
        )
    return _render_static(payload)


__all__ = ["render_kg_html"]
