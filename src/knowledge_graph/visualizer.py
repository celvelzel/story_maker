"""Structured knowledge-graph viewer.

知识图谱结构化展示模块：把 ``nx.MultiDiGraph`` 渲染成自包含的交互式 HTML 视图。

视觉语义 → 数据语义的映射
--------------------------
==============  ======================  ========================================
视觉通道         数据来源                 表达的含义
==============  ======================  ========================================
颜色 + 形状      ``entity_type``          区分人物 / 地点 / 物品 / 生物 / 事件
节点大小        ``importance_score``      重要性越高，节点越大
描边 + 光晕      重要性分级                核心实体带外发光，背景实体几乎无描边
边的颜色        ``relation``              按关系语义分组
线的粗细 / 虚实  ``confidence``            高置信度更粗，低置信度用虚线
时间轴          ``created_turn``          只看某个回合之前的世界
==============  ======================  ========================================

运行时依赖
----------
vis-network 运行时从已安装的 ``pyvis`` 包中读取并内联进 HTML，
所以生成的页面在离线环境、内嵌 iframe 里都能直接打开，不依赖 CDN。
"""
from __future__ import annotations

import html
import json
import logging
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

logger = logging.getLogger(__name__)

# ── palette ────────────────────────────────────────────────────────────

_BACKGROUND = "#06080f"

# 实体类型 → 颜色 / 形状 / 中文名。颜色和形状双编码，色觉障碍下也能区分。
_TYPE_STYLE: Dict[str, Dict[str, str]] = {
    "person":   {"color": "#22d3ee", "shape": "dot",      "label": "人物"},
    "location": {"color": "#4ade80", "shape": "triangle", "label": "地点"},
    "item":     {"color": "#fbbf24", "shape": "diamond",  "label": "物品"},
    "creature": {"color": "#f472b6", "shape": "star",     "label": "生物"},
    "event":    {"color": "#a78bfa", "shape": "square",   "label": "事件"},
    "unknown":  {"color": "#94a3b8", "shape": "triangleDown", "label": "未知"},
}

# 关系类型 → 颜色 / 中文名。关系色与实体色刻意错开，避免和节点撞色。
_RELATION_STYLE: Dict[str, Dict[str, str]] = {
    "located_at":    {"color": "#34d399", "label": "位于"},
    "possesses":     {"color": "#fbbf24", "label": "拥有"},
    "ally_of":       {"color": "#38bdf8", "label": "同盟"},
    "enemy_of":      {"color": "#fb7185", "label": "敌对"},
    "knows":         {"color": "#22d3ee", "label": "认识"},
    "part_of":       {"color": "#a78bfa", "label": "属于"},
    "caused_by":     {"color": "#fb923c", "label": "由此引发"},
    "causes":        {"color": "#fb923c", "label": "引发"},
    "has_attribute": {"color": "#94a3b8", "label": "具有属性"},
    "prevents":      {"color": "#f472b6", "label": "阻止"},
    "enables":       {"color": "#4ade80", "label": "使可能"},
    "follows":       {"color": "#60a5fa", "label": "跟随"},
    "related_to":    {"color": "#64748b", "label": "相关"},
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
        return (90, 106, 138)
    try:
        return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))
    except ValueError:
        return (90, 106, 138)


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
                   created_turn: int, context: str) -> str:
    """Build the hover card for an edge."""
    rows = [
        f"<div class='kgt-row'><span>置信度</span><b>{confidence:.2f}</b></div>",
        f"<div class='kgt-row'><span>建立回合</span><b>T{created_turn}</b></div>",
    ]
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


def _build_payload(graph: nx.MultiDiGraph) -> Dict[str, Any]:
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

        base = _hex_to_rgb(style["color"])
        dim = _rgb_to_hex(_mix(base, _hex_to_rgb(_BACKGROUND), 0.78))
        if tier == "core":
            border = _rgb_to_hex(_mix(base, (255, 255, 255), 0.55))
            border_width = 3
            shadow = True
        elif tier == "secondary":
            border = _rgb_to_hex(_mix(base, (255, 255, 255), 0.28))
            border_width = 2
            shadow = False
        else:
            border = _rgb_to_hex(_mix(base, (255, 255, 255), 0.10))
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
        context = str(data.get("context") or "")
        edges.append({
            "id": f"e{index}",
            "from": src,
            "to": tgt,
            "relation": relation,
            "relationLabel": style["label"],
            "color": style["color"],
            "width": round(1.0 + confidence * 2.2, 2),
            "dashes": confidence < 0.5,
            "confidence": round(confidence, 3),
            "createdTurn": created_turn,
            "context": context,
            "tooltip": _edge_tooltip(relation, style, confidence, created_turn, context),
        })

        source = raw_nodes.get(src, {"name": src, "type": _DEFAULT_TYPE})
        target = raw_nodes.get(tgt, {"name": tgt, "type": _DEFAULT_TYPE})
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

    turn_values = [0]
    for node in nodes:
        turn_values.append(node["createdTurn"])
        turn_values.append(node["lastTurn"])
    for edge in edges:
        turn_values.append(edge["createdTurn"])

    type_list = [
        {"type": etype, "label": _type_style(etype)["label"], "count": count}
        for etype, count in sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    relation_list = [
        {"relation": relation, "label": _relation_style(relation)["label"], "count": count}
        for relation, count in sorted(_count_relations(edges).items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "nodeCount": len(nodes),
            "edgeCount": len(edges),
            "typeCount": len(type_list),
            "turnMin": min(turn_values),
            "turnMax": max(turn_values),
            "types": type_list,
            "relations": relation_list,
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


def render_kg_html(graph: nx.MultiDiGraph, output_path: str = "") -> str:
    """Render the knowledge graph as a self-contained interactive HTML page.

    把知识图谱渲染成自包含的交互式 HTML 页面。

    参数:
        graph: NetworkX MultiDiGraph 知识图谱对象
        output_path: 可选。给出时把 HTML 写入该文件。

    返回:
        str: HTML 文档字符串

    降级机制:
        vis-network 运行时不可用时，返回静态的结构化 HTML（分组清单 + 关系表）。
    """
    try:
        payload = _build_payload(graph)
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
    并附上完整的关系表，信息不丢，只是不再可交互。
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
        cards = "".join(
            "<li class='kgs-card'>"
            f"<span class='kgs-name'>{_esc(node['name'])}</span>"
            f"<span class='kgs-meta'>重要性 {node['importance']:.2f} · 提及 {node['mentions']} · "
            f"T{node['createdTurn']}→T{node['lastTurn']}</span>"
            f"<span class='kgs-desc'>{_esc(node['description'])}</span>"
            "</li>"
            for node in sorted(entries, key=lambda n: -n["importance"])
        )
        sections.append(
            "<section class='kgs-section'>"
            f"<h3><i style='background:{style['color']}'></i>{_esc(style['label'])} "
            f"<span class='kgs-count'>{len(entries)}</span></h3>"
            f"<ul class='kgs-list'>{cards}</ul>"
            "</section>"
        )

    rows = "".join(
        "<tr>"
        f"<td>{_esc(edge['from'])}</td>"
        f"<td style='color:{edge['color']}'>{_esc(edge['relation'])}</td>"
        f"<td>{_esc(edge['to'])}</td>"
        f"<td>{edge['confidence']:.2f}</td>"
        "</tr>"
        for edge in payload["edges"]
    )

    body = "".join(sections) or "<p class='kgs-empty'>还没有实体——先在故事里行动，世界才会生长。</p>"
    table = (
        "<section class='kgs-section'><h3><i style='background:#64748b'></i>关系"
        f"<span class='kgs-count'>{meta['edgeCount']}</span></h3>"
        "<table class='kgs-table'><thead><tr><th>起点</th><th>关系</th><th>终点</th>"
        f"<th>置信度</th></tr></thead><tbody>{rows}</tbody></table></section>"
    )
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        "<title>知识图谱</title>"
        f"<style>{_STATIC_CSS}</style></head><body><div class='kgs'>"
        "<div class='kgs-head'><div class='kgs-title'>◈ Knowledge Graph</div>"
        f"<span class='kgs-chip'>{meta['nodeCount']} 实体 · {meta['edgeCount']} 关系 · "
        f"T{meta['turnMin']}–T{meta['turnMax']}</span></div>"
        f"{body}{table}</div></body></html>"
    )


def _fallback_html(graph: nx.MultiDiGraph) -> str:
    """Last-resort fallback: a structured static view of the graph."""
    try:
        payload = _build_payload(graph)
    except Exception:
        logger.exception("[KG][_fallback_html] payload build failed")
        return "<p>知识图谱渲染失败。</p>"
    return _render_static(payload)


_STATIC_CSS = """
* { box-sizing: border-box; }
body { margin: 0; background: #06080f; color: #e2e8f0;
       font-family: 'Noto Sans SC', 'Segoe UI', system-ui, sans-serif; font-size: 13px; }
.kgs { padding: 14px 16px 24px; }
.kgs-head { margin-bottom: 14px; }
.kgs-title { font-size: 13px; letter-spacing: .14em; text-transform: uppercase; color: #67e8f9; }
.kgs-chip { display: inline-block; margin-top: 8px; padding: 3px 10px; border-radius: 999px;
            font-size: 11px; color: #cbd5e1; background: rgba(148,163,184,.10);
            border: 1px solid rgba(148,163,184,.22); }
.kgs-section { margin-bottom: 18px; }
.kgs-section h3 { font-size: 12px; letter-spacing: .08em; color: #cbd5e1; margin: 0 0 8px;
                   display: flex; align-items: center; gap: 8px; }
.kgs-section h3 i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.kgs-count { color: #64748b; font-size: 11px; }
.kgs-list { list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }
.kgs-card { display: grid; gap: 3px; padding: 8px 10px; border-radius: 10px;
            background: rgba(148,163,184,.06); border: 1px solid rgba(148,163,184,.16); }
.kgs-name { color: #f1f5f9; font-weight: 600; }
.kgs-meta { color: #64748b; font-size: 11px; }
.kgs-desc { color: #94a3b8; font-size: 12px; }
.kgs-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.kgs-table th { text-align: left; color: #64748b; font-weight: 500;
                border-bottom: 1px solid rgba(148,163,184,.18); padding: 6px 8px; }
.kgs-table td { padding: 6px 8px; border-bottom: 1px solid rgba(148,163,184,.08); color: #cbd5e1; }
.kgs-empty { color: #64748b; }
""".strip()


_TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Knowledge Graph · StoryWeaver</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Noto+Sans+SC:wght@400;500;700&display=swap');
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  background: radial-gradient(circle at 25% 0%, #0b1226 0%, #06080f 62%);
  color: #e2e8f0;
  font-family: 'Rajdhani', 'Noto Sans SC', 'Segoe UI', system-ui, sans-serif;
  font-size: 13px;
  overflow: hidden;
}
.kgv { display: flex; flex-direction: column; height: 100%; }

/* ── header ─────────────────────────────────────────────── */
.kgv-head {
  padding: 9px 12px 8px;
  border-bottom: 1px solid rgba(34,211,238,.14);
  background: linear-gradient(180deg, rgba(34,211,238,.06), transparent);
}
.kgv-title {
  font-size: 12px; font-weight: 700; letter-spacing: .16em; text-transform: uppercase;
  color: #67e8f9; display: flex; align-items: center; gap: 6px;
}
.kgv-stats { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
.kgv-chip {
  font-size: 11px; padding: 2px 8px; border-radius: 999px; color: #cbd5e1;
  background: rgba(148,163,184,.10); border: 1px solid rgba(148,163,184,.20);
}
.kgv-chip b { color: #f1f5f9; font-weight: 600; }

/* ── toolbar ───────────────────────────────────────────── */
.kgv-toolbar { display: flex; flex-wrap: wrap; gap: 5px; padding: 8px 10px 6px; }
.kgv-search {
  flex: 1 1 120px; min-width: 100px; padding: 5px 9px; font-size: 12px; color: #e2e8f0;
  background: rgba(148,163,184,.08); border: 1px solid rgba(148,163,184,.20);
  border-radius: 8px; outline: none; font-family: inherit;
}
.kgv-search:focus { border-color: rgba(34,211,238,.55); box-shadow: 0 0 0 2px rgba(34,211,238,.10); }
.kgv-search::placeholder { color: #64748b; }
.kgv-btn {
  padding: 5px 9px; font-size: 11.5px; font-family: inherit; color: #94a3b8; cursor: pointer;
  background: rgba(148,163,184,.07); border: 1px solid rgba(148,163,184,.20);
  border-radius: 8px; transition: all .15s ease;
}
.kgv-btn:hover { color: #e2e8f0; border-color: rgba(34,211,238,.45); }
.kgv-btn.is-on {
  color: #06121a; background: linear-gradient(135deg, #22d3ee, #67e8f9);
  border-color: transparent; box-shadow: 0 0 12px rgba(34,211,238,.30);
}

/* ── type filters ──────────────────────────────────────── */
.kgv-types { display: flex; flex-wrap: wrap; gap: 5px; padding: 0 10px 8px; }
.kgv-type {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 999px;
  font-size: 11px; font-family: inherit; cursor: pointer; color: var(--c);
  background: var(--c-soft); border: 1px solid var(--c-line); transition: all .15s ease;
}
.kgv-type i { width: 8px; height: 8px; border-radius: 50%; background: var(--c); }
.kgv-type b { font-weight: 600; opacity: .85; }
.kgv-type.is-off { opacity: .34; filter: grayscale(.7); }
.kgv-type:hover { box-shadow: 0 0 10px var(--c-soft); }

/* ── stage ─────────────────────────────────────────────── */
.kgv-stage { position: relative; flex: 1; min-height: 0; }
#kgv-network { position: absolute; inset: 0; }
.kgv-panel {
  position: absolute; background: rgba(8,12,26,.93); border: 1px solid rgba(34,211,238,.22);
  border-radius: 10px; backdrop-filter: blur(6px); box-shadow: 0 10px 30px rgba(0,0,0,.45);
}
.kgv-empty {
  position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  text-align: center; color: #64748b; font-size: 12px; padding: 20px; pointer-events: none;
}
.kgv-empty.is-hidden { display: none; }

/* timeline */
.kgv-timeline {
  left: 8px; right: 8px; bottom: 6px; padding: 5px 10px 7px;
  display: flex; align-items: center; gap: 10px;
}
.kgv-tl-head {
  display: flex; justify-content: space-between; align-items: baseline;
  font-size: 10.5px; letter-spacing: .1em; color: #64748b; text-transform: uppercase;
  flex: none; gap: 6px;
}
.kgv-tl-head b { color: #67e8f9; font-size: 12px; letter-spacing: 0; }
.kgv-timeline input[type=range] { flex: 1; min-width: 0; margin: 0; accent-color: #22d3ee; }

/* detail card */
.kgv-detail {
  right: 8px; top: 8px; width: min(258px, calc(100% - 16px));
  max-height: calc(100% - 16px); overflow-y: auto; padding: 10px 11px; font-size: 12px;
}
.kgv-detail.is-hidden { display: none; }
.kgd-head { display: flex; align-items: flex-start; gap: 8px; }
.kgd-name { flex: 1; color: #f8fafc; font-size: 14px; font-weight: 700; line-height: 1.25; }
.kgd-close {
  flex: none; width: 20px; height: 20px; line-height: 1; cursor: pointer; font-size: 14px;
  color: #64748b; background: rgba(148,163,184,.10); border: 1px solid rgba(148,163,184,.20);
  border-radius: 6px;
}
.kgd-close:hover { color: #e2e8f0; }
.kgd-badges { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
.kgd-badge {
  font-size: 10.5px; padding: 2px 7px; border-radius: 999px; color: #cbd5e1;
  background: rgba(148,163,184,.10); border: 1px solid rgba(148,163,184,.20);
}
.kgd-bar { flex: 1; height: 5px; border-radius: 999px; background: rgba(148,163,184,.16); overflow: hidden; }
.kgd-bar i { display: block; height: 100%; border-radius: 999px; }
.kgd-importance { display: flex; align-items: center; gap: 8px; margin-top: 9px; }
.kgd-importance span { font-size: 11px; color: #94a3b8; font-variant-numeric: tabular-nums; }
.kgd-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 6px; margin-top: 9px; }
.kgd-cell { padding: 5px 7px; border-radius: 8px; background: rgba(148,163,184,.07); }
.kgd-cell span { display: block; font-size: 10px; color: #64748b; letter-spacing: .06em; }
.kgd-cell b { font-size: 12px; color: #e2e8f0; font-weight: 600; }
.kgd-section { margin-top: 10px; }
.kgd-section h4 {
  margin: 0 0 5px; font-size: 10.5px; letter-spacing: .1em; text-transform: uppercase; color: #64748b;
}
.kgd-desc { color: #cbd5e1; line-height: 1.5; font-size: 12px; }
.kgd-rel {
  display: flex; align-items: center; gap: 6px; width: 100%; text-align: left; cursor: pointer;
  padding: 4px 6px; margin-bottom: 3px; border-radius: 7px; font-family: inherit; font-size: 12px;
  color: #cbd5e1; background: rgba(148,163,184,.05); border: 1px solid transparent;
}
.kgd-rel:hover { background: rgba(34,211,238,.10); border-color: rgba(34,211,238,.28); }
.kgd-rel-rel { font-weight: 600; }
.kgd-rel-arrow { color: #475569; }
.kgd-rel-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.kgd-rel-turn { font-size: 10px; color: #475569; }
.kgd-actions { display: flex; gap: 6px; margin-top: 10px; }
.kgd-actions button {
  flex: 1; padding: 5px 6px; font-size: 11px; font-family: inherit; cursor: pointer; color: #94a3b8;
  background: rgba(148,163,184,.08); border: 1px solid rgba(148,163,184,.20); border-radius: 7px;
}
.kgd-actions button:hover { color: #e2e8f0; border-color: rgba(34,211,238,.45); }

/* ── vis tooltip ───────────────────────────────────────── */
.vis-tooltip {
  background: rgba(8,12,26,.96) !important; border: 1px solid rgba(34,211,238,.28) !important;
  border-radius: 9px !important; padding: 8px 10px !important; color: #e2e8f0 !important;
  font-family: 'Rajdhani', 'Noto Sans SC', sans-serif !important; font-size: 12px !important;
  box-shadow: 0 10px 28px rgba(0,0,0,.5) !important; max-width: 250px !important;
}
.kgt-title { color: #f8fafc; font-weight: 700; font-size: 13px; }
.kgt-type { display: flex; align-items: center; gap: 5px; color: #94a3b8; font-size: 11px; margin: 2px 0 6px; }
.kgt-type i { width: 8px; height: 8px; border-radius: 50%; }
.kgt-row { display: flex; justify-content: space-between; gap: 12px; font-size: 11.5px; padding: 1px 0; }
.kgt-row span { color: #64748b; }
.kgt-row b { color: #e2e8f0; font-weight: 600; text-align: right; }
.kgt-desc { margin-top: 5px; color: #cbd5e1; line-height: 1.45; font-size: 11.5px; }
.kgt-status { margin-top: 5px; border-top: 1px solid rgba(148,163,184,.14); padding-top: 4px; }
</style>
</head>
<body>
<div class="kgv">
  <div class="kgv-head">
    <div class="kgv-title">◈ Knowledge Graph</div>
    <div class="kgv-stats" id="kgv-stats"></div>
  </div>
  <div class="kgv-toolbar">
    <input id="kgv-search" class="kgv-search" type="search" placeholder="搜索实体…" autocomplete="off">
    <button id="kgv-btn-labels" class="kgv-btn is-on" title="显示 / 隐藏节点标签">标签</button>
    <button id="kgv-btn-rel" class="kgv-btn is-on" title="显示 / 隐藏关系标签">关系</button>
    <button id="kgv-btn-physics" class="kgv-btn is-on" title="物理布局开关">布局</button>
    <button id="kgv-btn-fit" class="kgv-btn" title="重置视图">复位</button>
  </div>
  <div class="kgv-types" id="kgv-types"></div>
  <div class="kgv-stage">
    <div id="kgv-network"></div>
    <div class="kgv-empty is-hidden" id="kgv-empty">还没有实体 —— 先在故事里行动，世界才会生长。</div>
    <div class="kgv-panel kgv-timeline is-hidden" id="kgv-timeline">
      <div class="kgv-tl-head"><span>时间轴</span><b id="kgv-turn-label">T0</b></div>
      <input id="kgv-turn" type="range" min="0" max="0" value="0" step="1">
    </div>
    <div class="kgv-panel kgv-detail is-hidden" id="kgv-detail"></div>
  </div>
</div>
<script>__VIS_RUNTIME__</script>
<script>window.kgPayload = __KG_PAYLOAD_JSON__;</script>
<script>__VIEWER_JS__</script>
</body>
</html>
""".strip()


_VIEWER_JS = r"""
(function () {
  var P = window.kgPayload;
  var TYPE_STYLE = P.typeStyles || {};
  var REL_STYLE = P.relationStyles || {};
  var DEFAULT_STYLE = TYPE_STYLE.unknown || { color: '#94a3b8', label: '未知' };

  var stage = document.getElementById('kgv-network');
  var detailBox = document.getElementById('kgv-detail');
  var emptyBox = document.getElementById('kgv-empty');
  var statsBox = document.getElementById('kgv-stats');
  var typesBox = document.getElementById('kgv-types');
  var timelineBox = document.getElementById('kgv-timeline');
  var turnInput = document.getElementById('kgv-turn');
  var turnLabel = document.getElementById('kgv-turn-label');
  var searchInput = document.getElementById('kgv-search');

  var byId = {};
  P.nodes.forEach(function (node) { byId[node.id] = node; });

  var state = {
    types: {},
    turn: P.meta.turnMax,
    labels: true,
    relLabels: P.meta.edgeCount <= 10,
    physics: P.meta.nodeCount > 0,
    search: '',
    selected: null,
    hovered: null,
    visibleNodes: {},
    visibleEdges: {}
  };
  P.meta.types.forEach(function (type) { state.types[type.type] = true; });

  function esc(value) {
    return String(value === undefined || value === null ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function hexToRgb(hex) {
    var value = String(hex || '').replace('#', '');
    if (value.length !== 6) { return [148, 163, 184]; }
    return [
      parseInt(value.substr(0, 2), 16),
      parseInt(value.substr(2, 2), 16),
      parseInt(value.substr(4, 2), 16)
    ];
  }

  function styleOf(node) {
    return TYPE_STYLE[node.type] || DEFAULT_STYLE;
  }

  /* ── static chrome ─────────────────────────────────────── */
  statsBox.innerHTML =
    '<span class="kgv-chip"><b>' + P.meta.nodeCount + '</b> 实体</span>' +
    '<span class="kgv-chip"><b>' + P.meta.edgeCount + '</b> 关系</span>' +
    '<span class="kgv-chip">回合 <b>T' + P.meta.turnMin + '–T' + P.meta.turnMax + '</b></span>';

  typesBox.innerHTML = P.meta.types.map(function (type) {
    var style = TYPE_STYLE[type.type] || DEFAULT_STYLE;
    var rgb = hexToRgb(style.color);
    return '<button class="kgv-type" data-type="' + esc(type.type) + '" style="--c:' + style.color +
      ';--c-soft:rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.12)' +
      ';--c-line:rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.34)">' +
      '<i></i>' + esc(type.label) + ' <b>' + type.count + '</b></button>';
  }).join('');

  if (P.meta.turnMax > P.meta.turnMin) {
    timelineBox.classList.remove('is-hidden');
    turnInput.min = P.meta.turnMin;
    turnInput.max = P.meta.turnMax;
    turnInput.value = P.meta.turnMax;
    turnLabel.textContent = 'T' + P.meta.turnMax;
  }

  // 按钮初始状态跟实际状态保持一致
  document.getElementById('kgv-btn-rel').classList.toggle('is-on', state.relLabels);
  document.getElementById('kgv-btn-physics').classList.toggle('is-on', state.physics);

  /* ── network ───────────────────────────────────────────── */
  var nodesDS = new vis.DataSet([]);
  var edgesDS = new vis.DataSet([]);

  var options = {
    autoResize: true,
    layout: { improvedLayout: true },
    physics: {
      enabled: state.physics,
      solver: 'forceAtlas2Based',
      forceAtlas2Based: {
        gravitationalConstant: -90,
        centralGravity: 0.02,
        springLength: 130,
        springConstant: 0.05,
        damping: 0.7,
        avoidOverlap: 0.9
      },
      stabilization: { iterations: 300, updateInterval: 25, fit: true },
      minVelocity: 0.6
    },
    interaction: {
      hover: true,
      tooltipDelay: 120,
      dragNodes: true,
      zoomView: true,
      navigationButtons: false,
      keyboard: false,
      multiselect: false
    },
    nodes: {
      borderWidthSelected: 3,
      shadow: { enabled: true, color: 'rgba(0,0,0,0.45)', size: 14, x: 0, y: 4 }
    },
    edges: {
      arrows: { to: { enabled: true, scaleFactor: 0.65 } },
      smooth: { type: 'curvedCW', roundness: 0.15 },
      font: {
        size: 10, color: '#cbd5e1', strokeWidth: 3, strokeColor: 'rgba(6,8,15,0.85)',
        align: 'middle', vadjust: -2
      },
      selectionWidth: 1.5
    }
  };

  var network = new vis.Network(stage, { nodes: nodesDS, edges: edgesDS }, options);
  // 暴露给调试与自动化检查
  window.kgNetwork = network;
  window.kgState = state;
  window.kgDebug = function () {
    var visible = [];
    P.nodes.forEach(function (node) { if (visibleNode(node)) { visible.push(node.id); } });
    return {
      turn: state.turn,
      visible: visible,
      dsIds: nodesDS.getIds(),
      sameDataset: nodesDS === network.body.data.nodes
    };
  };

  function toVisNode(node) {
    var style = styleOf(node);
    return {
      id: node.id,
      label: state.labels ? node.label : '',
      shape: node.shape,
      size: node.size,
      color: {
        background: style.color,
        border: node.borderColor,
        highlight: { background: style.color, border: '#ffffff' },
        hover: { background: style.color, border: '#ffffff' }
      },
      borderWidth: node.borderWidth,
      shadow: { enabled: node.shadow, color: 'rgba(0,0,0,0.5)', size: 16, x: 0, y: 4 },
      font: {
        color: '#e2e8f0', size: node.fontSize, strokeWidth: 3,
        strokeColor: 'rgba(6,8,15,0.9)', face: 'Rajdhani, Noto Sans SC, sans-serif',
        multi: true, align: 'center'
      },
      title: node.tooltip,
      kg: node
    };
  }

  function toVisEdge(edge) {
    return {
      id: edge.id,
      from: edge.from,
      to: edge.to,
      label: state.relLabels ? edge.relation : '',
      color: {
        color: edge.color,
        opacity: 0.85,
        highlight: edge.color,
        hover: edge.color,
        inherit: false
      },
      width: edge.width,
      dashes: edge.dashes,
      font: {
        size: 10, color: '#cbd5e1', strokeWidth: 3,
        strokeColor: 'rgba(6,8,15,0.85)', align: 'middle'
      },
      title: edge.tooltip,
      kg: edge
    };
  }

  function matchesSearch(node) {
    if (!state.search) { return true; }
    var haystack = (node.name + ' ' + node.typeLabel + ' ' + (node.description || '')).toLowerCase();
    return haystack.indexOf(state.search) >= 0;
  }

  function visibleNode(node) {
    return state.types[node.type] !== false && node.createdTurn <= state.turn && matchesSearch(node);
  }

  var fitTimer = null;

  function applyFilter() {
    var positions = {};
    try { positions = network.getPositions(); } catch (err) { positions = {}; }

    var visible = {};
    var visNodes = [];
    P.nodes.forEach(function (node) {
      if (!visibleNode(node)) { return; }
      visible[node.id] = true;
      visNodes.push(toVisNode(node));
    });
    var visEdges = [];
    var visibleEdgeIds = {};
    P.edges.forEach(function (edge) {
      if (!visible[edge.from] || !visible[edge.to] || edge.createdTurn > state.turn) { return; }
      visibleEdgeIds[edge.id] = true;
      visEdges.push(toVisEdge(edge));
    });

    nodesDS.clear();
    nodesDS.add(visNodes);
    edgesDS.clear();
    edgesDS.add(visEdges);
    state.visibleNodes = visible;
    state.visibleEdges = visibleEdgeIds;

    if (!state.physics) {
      var keep = {};
      Object.keys(positions).forEach(function (id) {
        if (visible[id]) { keep[id] = positions[id]; }
      });
      if (Object.keys(keep).length) { network.setPositions(keep); }
    }

    emptyBox.classList.toggle('is-hidden', visNodes.length > 0);
    if (state.selected && !visible[state.selected]) {
      state.selected = null;
      detailBox.classList.add('is-hidden');
    }
    paint();
    fitView(true);
    // 物理布局还在跑，稍后再适配一次，避免节点停在画布之外
    if (fitTimer) { clearTimeout(fitTimer); }
    fitTimer = setTimeout(function () { fitView(true); }, 700);
  }

  function fitView(animate) {
    if (!nodesDS.getIds().length) { return; }
    network.fit({
      padding: 56,
      animation: animate ? { duration: 300, easingFunction: 'easeInOutQuad' } : false
    });
  }

  function highlightSet() {
    var focus = state.hovered !== null && state.hovered !== undefined ? state.hovered : state.selected;
    if (focus === null || focus === undefined || !byId[focus]) { return null; }
    var set = {};
    set[focus] = true;
    try {
      network.getConnectedNodes(focus).forEach(function (id) { set[id] = true; });
    } catch (err) { /* 节点可能刚被过滤掉 */ }
    return set;
  }

  function paint() {
    var highlight = highlightSet();
    var updates = [];
    P.nodes.forEach(function (node) {
      // 只更新仍在画布上的节点：DataSet.update 对不存在的 id 会重新插入节点
      if (!state.visibleNodes[node.id]) { return; }
      var style = styleOf(node);
      var dimmed = highlight && !highlight[node.id];
      // 变暗颜色来自 payload（按实体类型预先算好的暗色），不依赖样式表
      var background = dimmed ? node.dimColor : style.color;
      var border = dimmed ? node.dimColor : node.borderColor;
      updates.push({
        id: node.id,
        color: {
          background: background,
          border: border,
          highlight: { background: background, border: '#ffffff' },
          hover: { background: background, border: '#ffffff' }
        }
      });
    });
    if (updates.length) { nodesDS.update(updates); }
  }

  /* ── detail card ───────────────────────────────────────── */
  function renderDetail(id) {
    var node = byId[id];
    if (!node) { detailBox.classList.add('is-hidden'); return; }
    var style = styleOf(node);
    var rgb = hexToRgb(style.color);
    var soft = 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.12)';
    var line = 'rgba(' + rgb[0] + ',' + rgb[1] + ',' + rgb[2] + ',.34)';

    var html = '<div class="kgd-head"><span class="kgd-name">' + esc(node.name) + '</span>' +
      '<button class="kgd-close" data-act="close" title="关闭">×</button></div>';
    html += '<div class="kgd-badges">' +
      '<span class="kgd-badge" style="color:' + style.color + ';border-color:' + line + ';background:' + soft + '">' +
      esc(node.typeLabel) + ' · ' + esc(node.type) + '</span>' +
      '<span class="kgd-badge">' + esc(node.tierLabel) + '</span>' +
      '<span class="kgd-badge">T' + node.createdTurn + ' → T' + node.lastTurn + '</span></div>';
    html += '<div class="kgd-importance"><div class="kgd-bar"><i style="width:' +
      Math.round(node.importance * 100) + '%;background:' + style.color + '"></i></div>' +
      '<span>' + node.importance.toFixed(2) + '</span></div>';
    html += '<div class="kgd-grid">' +
      '<div class="kgd-cell"><span>提及次数</span><b>' + node.mentions + '</b></div>' +
      '<div class="kgd-cell"><span>玩家提及</span><b>' + node.playerMentions + '</b></div>' +
      '<div class="kgd-cell"><span>关系数</span><b>' + node.degree + '</b></div>' +
      '<div class="kgd-cell"><span>出现回合</span><b>T' + node.createdTurn + '</b></div>' +
      '</div>';
    if (node.description) {
      html += '<div class="kgd-section"><h4>描述</h4><div class="kgd-desc">' +
        esc(node.description) + '</div></div>';
    }
    var statusKeys = Object.keys(node.status || {});
    if (statusKeys.length) {
      html += '<div class="kgd-section"><h4>状态</h4>';
      statusKeys.slice(0, 6).forEach(function (key) {
        html += '<div class="kgd-cell"><span>' + esc(key) + '</span><b>' +
          esc(node.status[key]) + '</b></div>';
      });
      html += '</div>';
    }
    if (node.emotion) {
      html += '<div class="kgd-section"><h4>情绪</h4><div class="kgd-desc">' +
        esc(node.emotion) + '</div></div>';
    }
    if (node.relations.length) {
      html += '<div class="kgd-section"><h4>关系 (' + node.relations.length + ')</h4>';
      node.relations.forEach(function (rel) {
        var relStyle = REL_STYLE[rel.relation] || REL_STYLE.related_to || { color: '#64748b' };
        html += '<button class="kgd-rel" data-node="' + esc(rel.targetId) + '">' +
          '<span class="kgd-rel-rel" style="color:' + relStyle.color + '">' +
          esc(rel.relationLabel) + '</span>' +
          '<span class="kgd-rel-arrow">' + (rel.direction === 'out' ? '→' : '←') + '</span>' +
          '<span class="kgd-rel-name">' + esc(rel.targetName) + '</span>' +
          '<span class="kgd-rel-turn">T' + rel.turn + '</span></button>';
      });
      html += '</div>';
    }
    html += '<div class="kgd-actions">' +
      '<button data-act="focus">定位</button>' +
      '<button data-act="neighbors">只看邻居</button></div>';

    detailBox.innerHTML = html;
    detailBox.classList.remove('is-hidden');
    detailBox.scrollTop = 0;
  }

  /* ── events ────────────────────────────────────────────── */
  network.on('click', function (params) {
    if (params.nodes && params.nodes.length) {
      state.selected = params.nodes[0];
      renderDetail(state.selected);
    } else {
      state.selected = null;
      detailBox.classList.add('is-hidden');
    }
    paint();
  });

  network.on('hoverNode', function (params) {
    state.hovered = params.node;
    paint();
  });

  network.on('blurNode', function () {
    state.hovered = null;
    paint();
  });

  network.on('doubleClick', function (params) {
    if (params.nodes && params.nodes.length) {
      network.focus(params.nodes[0], {
        scale: 1.3,
        animation: { duration: 400, easingFunction: 'easeInOutQuad' }
      });
    }
  });

  // 物理布局稳定后再适配一次，避免节点被挤出画布
  network.on('stabilizationIterationsDone', function () {
    fitView(true);
  });

  typesBox.addEventListener('click', function (event) {
    var button = event.target.closest('.kgv-type');
    if (!button) { return; }
    var type = button.getAttribute('data-type');
    state.types[type] = !state.types[type];
    button.classList.toggle('is-off', !state.types[type]);
    applyFilter();
  });

  searchInput.addEventListener('input', function () {
    state.search = searchInput.value.trim().toLowerCase();
    applyFilter();
  });

  turnInput.addEventListener('input', function () {
    state.turn = parseInt(turnInput.value, 10) || 0;
    turnLabel.textContent = 'T' + state.turn;
    applyFilter();
  });

  document.getElementById('kgv-btn-labels').addEventListener('click', function () {
    state.labels = !state.labels;
    this.classList.toggle('is-on', state.labels);
    var updates = P.nodes.map(function (node) {
      return { id: node.id, label: state.labels ? node.label : '' };
    }).filter(function (node) { return !!state.visibleNodes[node.id]; });
    if (updates.length) { nodesDS.update(updates); }
  });

  document.getElementById('kgv-btn-rel').addEventListener('click', function () {
    state.relLabels = !state.relLabels;
    this.classList.toggle('is-on', state.relLabels);
    var updates = P.edges.map(function (edge) {
      return { id: edge.id, label: state.relLabels ? edge.relation : '' };
    }).filter(function (edge) { return !!state.visibleEdges[edge.id]; });
    if (updates.length) { edgesDS.update(updates); }
  });

  document.getElementById('kgv-btn-physics').addEventListener('click', function () {
    state.physics = !state.physics;
    this.classList.toggle('is-on', state.physics);
    network.setOptions({ physics: { enabled: state.physics } });
  });

  document.getElementById('kgv-btn-fit').addEventListener('click', function () {
    resetView();
  });

  function resetView() {
    state.selected = null;
    state.hovered = null;
    state.search = '';
    searchInput.value = '';
    state.turn = P.meta.turnMax;
    turnInput.value = P.meta.turnMax;
    turnLabel.textContent = 'T' + P.meta.turnMax;
    P.meta.types.forEach(function (type) { state.types[type.type] = true; });
    Array.prototype.forEach.call(typesBox.querySelectorAll('.kgv-type'), function (button) {
      button.classList.remove('is-off');
    });
    detailBox.classList.add('is-hidden');
    applyFilter();
    network.fit({ animation: { duration: 400, easingFunction: 'easeInOutQuad' } });
  }

  detailBox.addEventListener('click', function (event) {
    var close = event.target.closest('[data-act="close"]');
    if (close) {
      state.selected = null;
      detailBox.classList.add('is-hidden');
      paint();
      return;
    }
    var focus = event.target.closest('[data-act="focus"]');
    if (focus && state.selected) {
      network.focus(state.selected, {
        scale: 1.4,
        animation: { duration: 400, easingFunction: 'easeInOutQuad' }
      });
      return;
    }
    var neighbours = event.target.closest('[data-act="neighbors"]');
    if (neighbours && state.selected) {
      var keep = {};
      keep[state.selected] = true;
      try {
        network.getConnectedNodes(state.selected).forEach(function (id) { keep[id] = true; });
      } catch (err) { /* 节点可能刚被过滤掉 */ }
      P.nodes.forEach(function (node) { state.types[node.type] = !!keep[node.id]; });
      Array.prototype.forEach.call(typesBox.querySelectorAll('.kgv-type'), function (button) {
        button.classList.toggle('is-off', !state.types[button.getAttribute('data-type')]);
      });
      applyFilter();
      return;
    }
    var link = event.target.closest('.kgd-rel[data-node]');
    if (link) {
      var target = link.getAttribute('data-node');
      if (byId[target]) {
        state.selected = target;
        renderDetail(target);
        network.focus(target, {
          scale: 1.25,
          animation: { duration: 350, easingFunction: 'easeInOutQuad' }
        });
        paint();
      }
    }
  });

  /* first paint */
  applyFilter();
  try {
    // 先把布局跑完再适配，首屏不会出现半散开的图
    network.stabilize(250);
  } catch (err) { /* 物理引擎不可用时忽略 */ }
  fitView(false);
})();
""".strip()


__all__ = ["render_kg_html"]
