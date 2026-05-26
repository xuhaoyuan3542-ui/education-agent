# -*- coding: utf-8 -*-
"""
report_generator.py
DiscussPilot 报告生成模块。

负责将任务信息、角色分配、参与度、观点墙、讨论时间轴、
诊断结果、助推提示和评分结果整合为 Markdown 报告。
"""

from __future__ import annotations

from typing import Dict, List, Any

import pandas as pd


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    将 DataFrame 转换为 Markdown 表格。
    """
    if df is None or df.empty:
        return "暂无数据。"

    return df.to_markdown(index=False)


def list_items(items: List[str]) -> str:
    """
    将字符串列表转换为 Markdown 列表。
    """
    if not items:
        return "- 暂无。"

    return "\n".join([f"- {item}" for item in items])


def viewpoint_section(viewpoint_wall: Dict[str, List[Dict[str, str]]]) -> str:
    """
    生成观点墙 Markdown 内容。
    """
    sections = []

    for category in ["支持观点", "反对观点", "证据材料", "疑问问题", "待确认内容"]:
        records = viewpoint_wall.get(category, [])
        sections.append(f"### {category}")

        if not records:
            sections.append("暂无。")
        else:
            for item in records:
                speaker = item.get("成员", "未知")
                content = item.get("内容", "")
                sections.append(f"- **{speaker}**：{content}")

        sections.append("")

    return "\n".join(sections)


def timeline_section(timeline: List[Dict[str, Any]]) -> str:
    """
    生成讨论过程时间轴 Markdown 内容。
    """
    if not timeline:
        return "暂无时间轴事件。"

    lines = []

    for event in timeline:
        round_no = event.get("轮次", "")
        speaker = event.get("成员", "未知")
        event_type = event.get("事件类型", "")
        label = event.get("标签", "")
        excerpt = event.get("发言摘录", "")
        explanation = event.get("说明", "")

        lines.append(
            f"- **第 {round_no} 轮之后｜{event_type}｜{label}**：{speaker} 发言“{excerpt}”。{explanation}"
        )

    return "\n".join(lines)


def diagnostics_section(diagnostics: List[Dict[str, Any]]) -> str:
    """
    生成问题诊断 Markdown 内容。
    """
    if not diagnostics:
        return "- 暂无诊断结果。"

    lines = []
    for item in diagnostics:
        status = "存在" if item.get("是否存在") else "未明显发现"
        lines.append(f"- **{item.get('问题')}**：{status}。{item.get('说明')}")

    return "\n".join(lines)


def booster_section(booster_prompts: List[Dict[str, str]]) -> str:
    """
    生成助推提示 Markdown 内容。
    """
    if not booster_prompts:
        return "- 暂无助推提示。"

    lines = []
    for item in booster_prompts:
        lines.append(f"- **{item.get('类型')}**：{item.get('提示')}")

    return "\n".join(lines)


def score_section(score: Dict[str, Any]) -> str:
    """
    生成评分 Markdown 内容。
    """
    items = score.get("items", [])
    total_score = score.get("total_score", 0)

    if not items:
        return "暂无评分。"

    df = pd.DataFrame(items)
    table = dataframe_to_markdown(df)

    return f"{table}\n\n**总分：{total_score}/100**"


def generate_final_advice(
    score: Dict[str, Any],
    diagnostics: List[Dict[str, Any]],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
) -> str:
    """
    根据评分、诊断和观点墙生成最终建议。
    """
    total_score = score.get("total_score", 0)
    problems = [item["问题"] for item in diagnostics if item.get("是否存在")]

    evidence_count = len(viewpoint_wall.get("证据材料", []))
    opposition_count = len(viewpoint_wall.get("反对观点", []))

    if total_score >= 85:
        level_text = "本次讨论整体质量较高，已经具备较好的主题聚焦、观点表达和协作基础。"
    elif total_score >= 70:
        level_text = "本次讨论已经形成基本结构，但仍需要在证据支撑、反方检验或结论表达上继续加强。"
    elif total_score >= 50:
        level_text = "本次讨论完成了初步交流，但讨论过程仍偏松散，需要主持人进一步组织节奏。"
    else:
        level_text = "本次讨论质量偏低，建议重新明确主题、分配角色，并按照阶段流程重新组织讨论。"

    advice_parts = [level_text]

    if "证据不足" in problems or evidence_count < 2:
        advice_parts.append("后续应优先补充具体案例、数据或课堂真实情境，避免只停留在态度判断。")

    if "观点单一" in problems or opposition_count == 0:
        advice_parts.append("小组应主动设置反方观察环节，用相反观点检验当前结论是否稳固。")

    if "参与不均衡" in problems:
        advice_parts.append("主持人需要控制单人发言时长，并邀请发言较少成员补充观点。")

    if "结论不清" in problems:
        advice_parts.append("最后阶段应使用“结论—理由—限制条件”的结构形成小组最终表达。")

    return "".join(advice_parts)


def generate_teacher_review(
    score: Dict[str, Any],
    diagnostics: List[Dict[str, Any]],
    participation_summary: Dict[str, Any],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
) -> Dict[str, List[str]]:
    """
    生成教师视角的课堂点评摘要。
    """
    total_score = score.get("total_score", 0)
    problems = [item["问题"] for item in diagnostics if item.get("是否存在")]
    silent_members = participation_summary.get("silent_members", [])
    evidence_count = len(viewpoint_wall.get("证据材料", []))
    opposition_count = len(viewpoint_wall.get("反对观点", []))

    highlights: List[str] = []
    concerns: List[str] = []
    followup_questions: List[str] = []

    if total_score >= 85:
        highlights.append("讨论整体结构较完整，已经能围绕主题形成观点、理由和阶段性结论。")
    elif total_score >= 70:
        highlights.append("小组已经完成基本讨论任务，具备继续深化和修正结论的基础。")
    else:
        concerns.append("讨论质量仍偏松散，教师需要介入帮助小组重新明确主题和讨论步骤。")

    if participation_summary.get("active_speakers", 0) >= 3:
        highlights.append("多数成员已经参与发言，具备小组协作的基本基础。")
    else:
        concerns.append("实际发言成员偏少，课堂上需要优先邀请未发言或低参与成员表达。")

    if evidence_count >= 2:
        highlights.append("讨论中已经出现一定数量的案例、理由或证据材料。")
    else:
        concerns.append("证据支撑不足，观点容易停留在态度判断。")
        followup_questions.append("你们能否补充一个真实课堂、作业或学习场景来支撑这个观点？")

    if opposition_count > 0:
        highlights.append("小组已经出现反方或补充观点，有助于避免过早达成单一结论。")
    else:
        concerns.append("反方检验不足，结论稳定性还需要进一步检查。")
        followup_questions.append("在什么情况下，你们现在的结论可能不成立？")

    if silent_members:
        concerns.append(f"{'、'.join(silent_members)} 尚未被识别到有效发言。")
        followup_questions.append("请发言较少的成员用一句话补充：我同意或不同意，因为……")

    if "可能跑题" in problems:
        followup_questions.append("你们刚才的讨论是否直接回答了原始主题？请用一句话重新对齐主题。")

    if "结论不清" in problems:
        followup_questions.append("请用“结论、理由、限制条件”的结构重新表达小组最终观点。")

    if not highlights:
        highlights.append("小组已经产生讨论记录，可作为下一轮教师追问和过程改进的基础。")

    if not concerns:
        concerns.append("暂无明显结构性问题，后续可继续提高证据质量和观点精确度。")

    if not followup_questions:
        followup_questions.append("你们的结论适用于所有情况吗？有没有需要补充的条件或例外？")

    return {
        "亮点": highlights[:3],
        "需要关注": concerns[:3],
        "教师追问": followup_questions[:3],
    }


def teacher_review_section(review: Dict[str, List[str]]) -> str:
    """
    生成教师点评 Markdown 内容。
    """
    lines: List[str] = []
    for title in ["亮点", "需要关注", "教师追问"]:
        lines.append(f"### {title}")
        lines.append(list_items(review.get(title, [])))
        lines.append("")
    return "\n".join(lines)


def generate_markdown_report(
    topic: str,
    task_goal: str,
    output_requirement: str,
    role_assignments: List[Dict[str, str]],
    stage_plan: List[Dict[str, str]],
    participation_df: pd.DataFrame,
    participation_summary: Dict[str, Any],
    participation_suggestions: List[str],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
    diagnostics: List[Dict[str, Any]],
    booster_prompts: List[Dict[str, str]],
    score: Dict[str, Any],
    timeline: List[Dict[str, Any]] | None = None,
) -> str:
    """
    生成完整 Markdown 讨论报告。
    """
    role_df = pd.DataFrame(role_assignments)
    stage_df = pd.DataFrame(stage_plan)

    existing_problems = [item["问题"] for item in diagnostics if item.get("是否存在")]
    problem_text = "、".join(existing_problems) if existing_problems else "暂未发现明显问题"

    final_advice = generate_final_advice(score, diagnostics, viewpoint_wall)
    teacher_review = generate_teacher_review(
        score=score,
        diagnostics=diagnostics,
        participation_summary=participation_summary,
        viewpoint_wall=viewpoint_wall,
    )

    report = f"""# 小组讨论报告

## 一、讨论主题

{topic or "未填写讨论主题"}

**讨论目标：**  
{task_goal or "暂无讨论目标。"}

**最终产出要求：**  
{output_requirement or "暂无最终产出要求。"}

---

## 二、小组成员与角色

{dataframe_to_markdown(role_df)}

---

## 三、讨论过程概览

### 1. 阶段安排

{dataframe_to_markdown(stage_df)}

### 2. 参与情况

{dataframe_to_markdown(participation_df)}

### 3. 参与度摘要

- 总发言次数：{participation_summary.get("total_count", 0)}
- 总发言字数：{participation_summary.get("total_chars", 0)}
- 实际发言人数：{participation_summary.get("active_speakers", 0)}
- 未发言成员：{"、".join(participation_summary.get("silent_members", [])) if participation_summary.get("silent_members") else "无"}
- 贡献较明显成员：{"、".join(participation_summary.get("top_contributors", [])) if participation_summary.get("top_contributors") else "暂无"}
- 低贡献成员：{"、".join(participation_summary.get("low_contribution_members", [])) if participation_summary.get("low_contribution_members") else "暂无"}
- 主要问题：{problem_text}

### 4. 参与建议

{list_items(participation_suggestions)}

---

## 四、讨论过程时间轴

{timeline_section(timeline or [])}

---

## 五、观点整理

{viewpoint_section(viewpoint_wall)}

---

## 六、问题诊断

{diagnostics_section(diagnostics)}

---

## 七、助推提示

{booster_section(booster_prompts)}

---

## 八、讨论质量评分

{score_section(score)}

---

## 九、教师点评摘要

{teacher_review_section(teacher_review)}

---

## 十、最终建议

{final_advice}
"""

    return report
