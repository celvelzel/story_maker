---
name: StoryWeaver
description: A living genealogy of story, with the narrative and recorded world changes side by side.
colors:
  primary: "#AD3925"
  pine: "#103F34"
  ink: "#172F29"
  muted: "#52645A"
  paper: "#FAF8F1"
  raised: "#FFFDF7"
  rule: "#D6D0C2"
typography:
  display:
    fontFamily: "Newsreader, Georgia, serif"
  controls:
    fontFamily: "Manrope, Microsoft YaHei, sans-serif"
---

# Design System: StoryWeaver

## Overview

关系谱系册把叙事和世界变化放在同一阅读顺序中。开局的植物线稿用三个编号标记示意分枝。进入故事后，由真实图谱和时间轴承接这层含义。示意图不充当游戏数据。

## Colors

暖白纸面承载深墨绿正文，松绿用于图谱工具和已选回合。朱红用于主行动、玩家标记和当回合新增实体的描边。图谱类型同时使用形状和文字，关系变化有逐项说明。

## Typography

Newsreader 用于书名、标题和叙事，Manrope 用于操作、输入和数据。两套拉丁字体从 static/fonts 本地加载，授权文件随字体存放。中文回退到系统宋体或黑体。正文允许自然换行，档案名与实体名应能在窄栏折行。

## Layout

桌面开局左侧选择题材，右侧展示原创矢量植物插画。游玩时按 55% 和 45% 分配剧情和图谱。900px 及以下按剧情、分支、自由行动、图谱、评估的顺序堆叠。侧栏保留重新开局、存档、策略和诊断。

## Elevation & Depth

用细分隔线区分章节与栏位，主要阅读面保持连续。输入和可操作控件使用浅色底与清晰边框。

## Components

- 开局主按钮使用朱红实色。重新选择题材时允许返回当前游戏。
- 分支按钮左对齐，意图与风险随各分支显示。自由输入跟随选项滚动。
- 图谱时间轴覆盖当前回合。无变化时显示空记录，节点详情与历史来自已记录字段。
- 本地 SVG 位于 src/ui/layout/assets。图谱在独立 iframe 内渲染，主题修改需同步检查其模板。

## Do's and Don'ts

保留键盘焦点、加载反馈、禁用状态和窄屏换行。不要用固定输入栏遮挡行动，也不要将历史视图描述为完整的世界快照。每次调整后用虚构数据检查桌面和手机上的正文、分支、时间轴及存档入口。
