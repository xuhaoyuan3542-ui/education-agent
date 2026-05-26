# -*- coding: utf-8 -*-
"""
analyzer.py
DiscussPilot 核心分析模块。

升级内容：
1. 保留原有批量讨论文本分析能力
2. 增加实时讨论卡住识别
3. 增加实时助推提示生成
4. 增加讨论过程时间轴 timeline
5. 支持 DeepSeek API 增强分析
6. 无 API Key 时自动使用本地规则
7. DeepSeek 调用失败时自动回退本地规则
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Dict, List, Any, Tuple

import pandas as pd


SUPPORT_KEYWORDS = [
    "我觉得",
    "我认为",
    "可能",
    "会导致",
    "会让",
    "关键是",
    "本质上",
    "应该",
    "需要",
    "可以说",
]

OPPOSITION_KEYWORDS = [
    "但是",
    "但",
    "不过",
    "相反",
    "也可以",
    "另一方面",
    "可是",
    "不能一概而论",
    "不同意",
    "反过来",
]

EVIDENCE_KEYWORDS = [
    "比如",
    "例如",
    "数据",
    "研究",
    "案例",
    "因为",
    "根据",
    "显示",
    "说明",
    "场景",
]

QUESTION_KEYWORDS = [
    "吗",
    "是否",
    "为什么",
    "怎么",
    "如何",
    "是不是",
    "？",
    "?",
]

CONCLUSION_KEYWORDS = [
    "所以",
    "因此",
    "结论是",
    "总结",
    "综上",
    "可以说",
    "最终",
    "我们认为",
]

AGREE_KEYWORDS = [
    "我同意",
    "同意",
    "对",
    "是的",
    "没问题",
    "可以",
    "合理",
    "差不多",
    "没错",
]

PROGRESS_KEYWORDS = [
    "但是",
    "不过",
    "比如",
    "例如",
    "因为",
    "所以",
    "为什么",
    "怎么",
    "如何",
    "相反",
    "另一方面",
    "如果",
    "那么",
    "证据",
    "案例",
]


def parse_discussion_lines(discussion_text: str) -> List[Dict[str, str]]:
    """
    解析讨论文本。

    支持：
    A：内容
    A: 内容
    张三：内容
    """
    if not discussion_text or not discussion_text.strip():
        return []

    parsed: List[Dict[str, str]] = []

    for raw_line in discussion_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        match = re.match(r"^(.{1,20}?)[：:]\s*(.+)$", line)
        if match:
            speaker = match.group(1).strip()
            content = match.group(2).strip()
            if speaker and content:
                parsed.append({"speaker": speaker, "content": content})
        else:
            parsed.append({"speaker": "未知", "content": line})

    return parsed


def split_sentences(text: str) -> List[str]:
    """
    将中文文本粗略切分为句子。
    """
    if not text:
        return []

    parts = re.split(r"[。！？!?；;]\s*", text)
    return [part.strip() for part in parts if part.strip()]


def contains_any(text: str, keywords: List[str]) -> bool:
    """
    判断文本是否包含任一关键词。
    """
    return any(keyword in text for keyword in keywords)


def get_topic_keywords(topic: str) -> List[str]:
    """
    从讨论主题中提取简易关键词。
    """
    if not topic:
        return []

    cleaned = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", topic)
    raw_words = cleaned.split()

    keywords: List[str] = []

    for word in raw_words:
        word = word.strip()
        if len(word) >= 2:
            keywords.append(word)

    if not keywords and len(topic.strip()) >= 2:
        compact = re.sub(r"\s+", "", topic.strip())
        candidates = [
            compact[i : i + 2]
            for i in range(0, max(len(compact) - 1, 0), 2)
            if len(compact[i : i + 2]) >= 2
        ]
        keywords.extend(candidates[:5])

    extra_terms = ["AI", "生成式AI", "学生", "学习", "讨论", "课堂", "观点"]
    for term in extra_terms:
        if term in topic and term not in keywords:
            keywords.append(term)

    return list(dict.fromkeys(keywords))


def is_low_value_utterance(content: str) -> bool:
    """
    判断是否可能是低信息量发言。
    """
    text = (content or "").strip()
    if not text:
        return True

    low_value_texts = {
        "对",
        "嗯",
        "是的",
        "同意",
        "我同意",
        "可以",
        "没错",
        "差不多",
        "不知道",
        "没有了",
    }

    if text in low_value_texts:
        return True

    has_substance_signal = any(
        contains_any(text, keywords)
        for keywords in [
            SUPPORT_KEYWORDS,
            OPPOSITION_KEYWORDS,
            EVIDENCE_KEYWORDS,
            QUESTION_KEYWORDS,
            CONCLUSION_KEYWORDS,
            PROGRESS_KEYWORDS,
        ]
    )

    if len(text) < 8 and not has_substance_signal:
        return True

    if len(text) < 12 and contains_any(text, AGREE_KEYWORDS) and not has_substance_signal:
        return True

    return False


def analyze_line_contribution(
    content: str,
    topic_keywords: List[str],
) -> Dict[str, Any]:
    """
    分析单条发言的贡献信号。
    """
    text = content or ""
    topic_hit = any(keyword in text for keyword in topic_keywords) if topic_keywords else False
    has_support = contains_any(text, SUPPORT_KEYWORDS)
    has_opposition = contains_any(text, OPPOSITION_KEYWORDS)
    has_evidence = contains_any(text, EVIDENCE_KEYWORDS)
    has_question = contains_any(text, QUESTION_KEYWORDS)
    has_conclusion = contains_any(text, CONCLUSION_KEYWORDS)
    has_progress = contains_any(text, PROGRESS_KEYWORDS)
    low_value = is_low_value_utterance(text)

    effective = (
        not low_value
        and (
            has_support
            or has_opposition
            or has_evidence
            or has_question
            or has_conclusion
            or has_progress
            or topic_hit
            or len(text.strip()) >= 18
        )
    )

    return {
        "topic_hit": topic_hit,
        "has_support": has_support,
        "has_opposition": has_opposition,
        "has_evidence": has_evidence,
        "has_question": has_question,
        "has_conclusion": has_conclusion,
        "has_progress": has_progress,
        "low_value": low_value,
        "effective": effective,
    }


def has_followup_impact(current: Dict[str, str], next_item: Dict[str, str] | None) -> bool:
    """
    粗略判断当前发言是否引发了下一轮回应或推进。
    """
    if not next_item:
        return False

    if current.get("speaker") == next_item.get("speaker"):
        return False

    next_text = next_item.get("content", "")
    current_signal = analyze_line_contribution(current.get("content", ""), [])

    response_markers = ["刚才", "你说", "这个", "这点", "我同意", "但是", "不过", "为什么", "所以"]
    next_has_response_signal = (
        contains_any(next_text, response_markers)
        or contains_any(next_text, AGREE_KEYWORDS)
        or contains_any(next_text, OPPOSITION_KEYWORDS)
        or contains_any(next_text, QUESTION_KEYWORDS)
        or contains_any(next_text, EVIDENCE_KEYWORDS)
    )

    return bool(
        next_has_response_signal
        and (
            current_signal.get("effective")
            or current_signal.get("has_question")
            or current_signal.get("has_opposition")
        )
    )


def calculate_participation(
    parsed_lines: List[Dict[str, str]],
    members: List[str],
    topic: str = "",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    计算参与度与综合贡献度统计。
    """
    members = members or ["A", "B", "C", "D"]

    count_map = Counter()
    char_map = Counter()
    effective_map = Counter()
    low_value_map = Counter()
    support_map = Counter()
    opposition_map = Counter()
    evidence_map = Counter()
    question_map = Counter()
    conclusion_map = Counter()
    topic_hit_map = Counter()
    influence_map = Counter()

    topic_keywords = get_topic_keywords(topic)

    for index, item in enumerate(parsed_lines):
        speaker = item["speaker"]
        content = item["content"]
        signals = analyze_line_contribution(content, topic_keywords)

        count_map[speaker] += 1
        char_map[speaker] += len(content)

        if signals["effective"]:
            effective_map[speaker] += 1
        if signals["low_value"]:
            low_value_map[speaker] += 1
        if signals["has_support"]:
            support_map[speaker] += 1
        if signals["has_opposition"]:
            opposition_map[speaker] += 1
        if signals["has_evidence"]:
            evidence_map[speaker] += 1
        if signals["has_question"]:
            question_map[speaker] += 1
        if signals["has_conclusion"]:
            conclusion_map[speaker] += 1
        if signals["topic_hit"]:
            topic_hit_map[speaker] += 1
        if has_followup_impact(item, parsed_lines[index + 1] if index + 1 < len(parsed_lines) else None):
            influence_map[speaker] += 1

    total_count = sum(count_map.values())
    total_chars = sum(char_map.values())
    raw_score_map = Counter()

    rows = []
    all_speakers = list(dict.fromkeys(members + list(count_map.keys())))

    for member in all_speakers:
        count = count_map.get(member, 0)
        chars = char_map.get(member, 0)
        ratio = count / total_count if total_count > 0 else 0
        effective_count = effective_map.get(member, 0)
        low_value_count = low_value_map.get(member, 0)

        raw_score = (
            effective_count * 2
            + support_map.get(member, 0) * 1.5
            + opposition_map.get(member, 0) * 2
            + evidence_map.get(member, 0) * 2
            + question_map.get(member, 0) * 1.5
            + conclusion_map.get(member, 0) * 1.5
            + topic_hit_map.get(member, 0)
            + influence_map.get(member, 0) * 2
            - low_value_count
        )
        raw_score = max(raw_score, 0)
        raw_score_map[member] = raw_score

        quality_ratio = effective_count / count if count > 0 else 0

        if count == 0:
            level = "未参与"
        elif raw_score >= 12 and quality_ratio >= 0.5:
            level = "高贡献"
        elif raw_score >= 6:
            level = "有效参与"
        elif effective_count > 0:
            level = "低贡献"
        else:
            level = "待激活"

        rows.append(
            {
                "成员": member,
                "发言次数": count,
                "发言字数": chars,
                "发言占比": round(ratio * 100, 2),
                "有效发言": effective_count,
                "低效发言": low_value_count,
                "观点次数": support_map.get(member, 0),
                "反方次数": opposition_map.get(member, 0),
                "证据次数": evidence_map.get(member, 0),
                "问题次数": question_map.get(member, 0),
                "总结次数": conclusion_map.get(member, 0),
                "回应影响": influence_map.get(member, 0),
                "有效率": round(quality_ratio * 100, 2),
                "贡献分": round(raw_score, 1),
                "贡献等级": level,
            }
        )

    df = pd.DataFrame(rows)
    total_contribution = sum(raw_score_map.values())
    if total_contribution > 0:
        df["贡献占比"] = df["成员"].apply(
            lambda member: round(raw_score_map.get(member, 0) / total_contribution * 100, 2)
        )
    else:
        df["贡献占比"] = 0

    silent_members = [m for m in members if count_map.get(m, 0) == 0]
    low_contribution_members = [
        row["成员"]
        for row in rows
        if row["发言次数"] > 0 and row["贡献等级"] in ["低贡献", "待激活"]
    ]

    max_ratio = 0
    dominant_member = None

    if total_count > 0:
        for speaker, count in count_map.items():
            ratio = count / total_count
            if ratio > max_ratio:
                max_ratio = ratio
                dominant_member = speaker

    imbalance = max_ratio > 0.5 if total_count > 0 else False

    summary = {
        "total_count": total_count,
        "total_chars": total_chars,
        "active_speakers": len([m for m in members if count_map.get(m, 0) > 0]),
        "silent_members": silent_members,
        "imbalance": imbalance,
        "dominant_member": dominant_member,
        "max_ratio": round(max_ratio * 100, 2),
        "total_contribution": round(total_contribution, 1),
        "low_contribution_members": low_contribution_members,
        "top_contributors": [
            member
            for member, _score in sorted(raw_score_map.items(), key=lambda item: item[1], reverse=True)[:3]
            if _score > 0
        ],
    }

    return df, summary


def build_participation_suggestions(participation_summary: Dict[str, Any]) -> List[str]:
    """
    根据参与度统计生成建议。
    """
    suggestions = []

    silent_members = participation_summary.get("silent_members", [])
    if silent_members:
        suggestions.append(
            f"{'、'.join(silent_members)} 成员尚未发言，建议主持人主动邀请其补充观点。"
        )

    if participation_summary.get("imbalance"):
        dominant_member = participation_summary.get("dominant_member")
        max_ratio = participation_summary.get("max_ratio")
        suggestions.append(
            f"{dominant_member} 成员发言占比约 {max_ratio}%，存在发言集中现象，建议减少单人连续输出，增加轮流发言。"
        )

    low_contribution_members = participation_summary.get("low_contribution_members", [])
    if low_contribution_members:
        suggestions.append(
            f"{'、'.join(low_contribution_members)} 虽然已有发言，但有效观点、证据、问题或总结较少，建议主持人邀请其补充理由、例子或反方检验。"
        )

    top_contributors = participation_summary.get("top_contributors", [])
    if top_contributors:
        suggestions.append(
            f"{'、'.join(top_contributors)} 对讨论推进贡献较明显，可请其进一步帮助小组整理分歧或形成阶段总结。"
        )

    if not suggestions:
        suggestions.append("当前小组成员均有参与，整体发言结构与贡献质量较为正常。")

    return suggestions


def extract_viewpoint_wall(
    parsed_lines: List[Dict[str, str]],
) -> Dict[str, List[Dict[str, str]]]:
    """
    使用本地规则提取并分类观点墙。
    """
    wall = {
        "支持观点": [],
        "反对观点": [],
        "证据材料": [],
        "疑问问题": [],
        "待确认内容": [],
    }

    for item in parsed_lines:
        speaker = item["speaker"]
        content = item["content"]
        sentences = split_sentences(content)

        if not sentences:
            sentences = [content]

        for sentence in sentences:
            added = False

            if contains_any(sentence, QUESTION_KEYWORDS):
                wall["疑问问题"].append({"成员": speaker, "内容": sentence})
                added = True

            if contains_any(sentence, EVIDENCE_KEYWORDS):
                wall["证据材料"].append({"成员": speaker, "内容": sentence})
                added = True

            if contains_any(sentence, OPPOSITION_KEYWORDS):
                wall["反对观点"].append({"成员": speaker, "内容": sentence})
                added = True

            if contains_any(sentence, SUPPORT_KEYWORDS):
                wall["支持观点"].append({"成员": speaker, "内容": sentence})
                added = True

            if not added and len(sentence) >= 8:
                wall["待确认内容"].append({"成员": speaker, "内容": sentence})

    return wall


def detect_early_consensus(parsed_lines: List[Dict[str, str]]) -> bool:
    """
    判断是否存在过早共识。

    规则：
    前 4 轮中如果出现 2 次及以上明显附和表达，则提示过早共识。
    """
    early_lines = parsed_lines[:4]
    agree_count = 0

    for item in early_lines:
        content = item["content"]
        if contains_any(content, AGREE_KEYWORDS):
            agree_count += 1

    return agree_count >= 2


def diagnose_discussion(
    topic: str,
    parsed_lines: List[Dict[str, str]],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
    participation_summary: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    诊断讨论问题。
    """
    diagnostics: List[Dict[str, Any]] = []

    full_text = " ".join([item["content"] for item in parsed_lines])
    total_lines = len(parsed_lines)

    topic_keywords = get_topic_keywords(topic)
    topic_hit_count = sum(full_text.count(keyword) for keyword in topic_keywords)
    topic_focus_problem = bool(topic_keywords and topic_hit_count < max(1, total_lines // 4))

    diagnostics.append(
        {
            "问题": "可能跑题",
            "是否存在": topic_focus_problem,
            "说明": "讨论文本中主题关键词出现较少，可能需要重新聚焦讨论主题。"
            if topic_focus_problem
            else "讨论文本与主题存在一定关联，暂未发现明显跑题。",
        }
    )

    opposition_count = len(viewpoint_wall.get("反对观点", []))
    diagnostics.append(
        {
            "问题": "观点单一",
            "是否存在": opposition_count == 0,
            "说明": "暂未识别到反对或补充观点，讨论可能过早趋同。"
            if opposition_count == 0
            else "已经出现反对、转折或补充性观点，观点结构较为丰富。",
        }
    )

    evidence_count = len(viewpoint_wall.get("证据材料", []))
    diagnostics.append(
        {
            "问题": "证据不足",
            "是否存在": evidence_count < 2,
            "说明": "证据材料少于 2 条，建议补充案例、数据或课堂真实情境。"
            if evidence_count < 2
            else "已经出现一定数量的案例或理由，证据基础较好。",
        }
    )

    conclusion_count = sum(full_text.count(keyword) for keyword in CONCLUSION_KEYWORDS)
    logic_markers = ["因为", "所以", "因此", "如果", "那么", "导致", "说明"]
    logic_marker_count = sum(full_text.count(keyword) for keyword in logic_markers)

    logic_jump = total_lines >= 4 and logic_marker_count <= 1
    diagnostics.append(
        {
            "问题": "逻辑跳跃",
            "是否存在": logic_jump,
            "说明": "讨论中因果连接、推理连接较少，可能存在从判断直接跳到结论的问题。"
            if logic_jump
            else "讨论中存在一定的因果或推理表达，逻辑衔接基本可见。",
        }
    )

    early_consensus = detect_early_consensus(parsed_lines)
    diagnostics.append(
        {
            "问题": "过早共识",
            "是否存在": early_consensus,
            "说明": "前几轮中出现连续附和表达，建议加入反方检验。"
            if early_consensus
            else "暂未发现明显的早期连续附和。",
        }
    )

    diagnostics.append(
        {
            "问题": "参与不均衡",
            "是否存在": bool(participation_summary.get("imbalance")),
            "说明": "存在单个成员发言占比超过 50% 的情况，建议主持人进行轮流发言调节。"
            if participation_summary.get("imbalance")
            else "暂未发现严重参与不均衡。",
        }
    )

    conclusion_unclear = conclusion_count == 0
    diagnostics.append(
        {
            "问题": "结论不清",
            "是否存在": conclusion_unclear,
            "说明": "讨论中缺少“所以、因此、结论是”等总结性表达，最终结论可能不够清晰。"
            if conclusion_unclear
            else "讨论中已经出现总结性表达，具备形成结论的基础。",
        }
    )

    return diagnostics


def detect_discussion_stuck(
    parsed_lines: List[Dict[str, str]],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
    participation_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    实时识别讨论是否卡住。

    规则：
    1. 最近 3 轮平均字数少于 10 字：可能表达停滞
    2. 最近 3 轮连续附和：可能过早共识
    3. 最近 5 轮缺少推进词：讨论缺少深化
    4. 证据材料为 0：证据不足
    5. 反对观点为 0 且发言轮次达到 4：观点单一
    6. 单人发言占比超过 50%：参与不均衡
    """
    reasons: List[str] = []
    next_actions: List[str] = []

    total_rounds = len(parsed_lines)

    if total_rounds == 0:
        return {
            "stuck_level": "尚未开始",
            "risk_score": 0,
            "reasons": ["当前还没有讨论记录。"],
            "next_action": "请先由记录员录入第一条小组发言。",
            "triggered": False,
        }

    recent_3 = parsed_lines[-3:]
    recent_5 = parsed_lines[-5:]

    if len(recent_3) >= 3:
        avg_len = sum(len(item["content"]) for item in recent_3) / 3
        if avg_len < 10:
            reasons.append("最近 3 轮发言较短，可能出现表达停滞。")
            next_actions.append("请主持人要求成员补充理由，而不是只表达态度。")

    if len(recent_3) >= 3:
        agree_count = sum(
            1 for item in recent_3 if contains_any(item["content"], AGREE_KEYWORDS)
        )
        if agree_count >= 2:
            reasons.append("最近几轮附和表达较多，可能过早形成共识。")
            next_actions.append("请反方观察员提出一个相反观点，检验当前结论。")

    if len(recent_5) >= 4:
        progress_count = sum(
            1 for item in recent_5 if contains_any(item["content"], PROGRESS_KEYWORDS)
        )
        if progress_count == 0:
            reasons.append("最近几轮缺少转折、证据、因果或问题表达，讨论推进不足。")
            next_actions.append("请补充一个案例、一个问题或一个不同角度。")

    evidence_count = len(viewpoint_wall.get("证据材料", []))
    if total_rounds >= 3 and evidence_count == 0:
        reasons.append("目前尚未识别到明确证据材料。")
        next_actions.append("请补充一个真实课堂场景、数据、案例或具体经历。")

    opposition_count = len(viewpoint_wall.get("反对观点", []))
    if total_rounds >= 4 and opposition_count == 0:
        reasons.append("目前尚未识别到反方或补充观点，观点结构偏单一。")
        next_actions.append("请尝试回答：在什么情况下刚才的观点可能不成立？")

    if participation_summary.get("imbalance"):
        dominant_member = participation_summary.get("dominant_member")
        max_ratio = participation_summary.get("max_ratio")
        reasons.append(f"{dominant_member} 成员发言占比约 {max_ratio}%，参与不够均衡。")
        next_actions.append("请主持人邀请发言较少的成员补充一个不同角度。")

    risk_score = len(reasons)

    if risk_score == 0:
        stuck_level = "正常推进"
        next_action = "当前讨论推进正常，可以继续围绕主题补充观点、证据和反方检验。"
        triggered = False
    elif risk_score <= 2:
        stuck_level = "轻度卡住"
        next_action = next_actions[0] if next_actions else "建议补充一个具体理由或案例。"
        triggered = True
    else:
        stuck_level = "明显卡住"
        next_action = "；".join(next_actions[:2]) if next_actions else "建议重新聚焦主题并补充证据。"
        triggered = True

    return {
        "stuck_level": stuck_level,
        "risk_score": risk_score,
        "reasons": reasons if reasons else ["暂未发现明显卡住信号。"],
        "next_action": next_action,
        "triggered": triggered,
    }


def build_discussion_timeline(
    parsed_lines: List[Dict[str, str]],
    topic: str,
) -> List[Dict[str, Any]]:
    """
    构建讨论过程时间轴。

    时间轴只标注两类事件：
    1. 观点提出
    2. 问题出现

    每个事件都绑定到具体发言轮次。
    """
    timeline: List[Dict[str, Any]] = []

    if not parsed_lines:
        return timeline

    topic_keywords = get_topic_keywords(topic)

    support_count = 0
    opposition_count = 0
    evidence_count = 0
    conclusion_count = 0
    agree_streak = 0

    speaker_counter = Counter()

    for index, item in enumerate(parsed_lines, start=1):
        speaker = item.get("speaker", "未知")
        content = item.get("content", "")

        speaker_counter[speaker] += 1

        is_support = contains_any(content, SUPPORT_KEYWORDS)
        is_opposition = contains_any(content, OPPOSITION_KEYWORDS)
        is_evidence = contains_any(content, EVIDENCE_KEYWORDS)
        is_question = contains_any(content, QUESTION_KEYWORDS)
        is_conclusion = contains_any(content, CONCLUSION_KEYWORDS)
        is_agree = contains_any(content, AGREE_KEYWORDS)

        if is_support:
            support_count += 1
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "观点提出",
                    "标签": "支持观点",
                    "说明": "该发言提出了对主题的正向判断或核心看法。",
                }
            )

        if is_opposition:
            opposition_count += 1
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "观点提出",
                    "标签": "反对/补充观点",
                    "说明": "该发言包含转折、反方或补充性观点，推动了观点分化。",
                }
            )

        if is_evidence:
            evidence_count += 1
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "观点提出",
                    "标签": "证据材料",
                    "说明": "该发言提供了案例、理由、场景或证据支撑。",
                }
            )

        if is_question:
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "观点提出",
                    "标签": "疑问问题",
                    "说明": "该发言提出了需要继续讨论或澄清的问题。",
                }
            )

        if is_conclusion:
            conclusion_count += 1
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "观点提出",
                    "标签": "阶段性结论",
                    "说明": "该发言尝试对前面讨论进行总结或形成结论。",
                }
            )

        # 问题 1：过早共识
        if is_agree:
            agree_streak += 1
        else:
            agree_streak = 0

        if index <= 5 and agree_streak >= 2:
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "问题出现",
                    "标签": "过早共识",
                    "说明": "前几轮连续出现附和表达，小组可能过快形成一致意见，缺少反方检验。",
                }
            )

        # 问题 2：证据不足
        if index >= 4 and evidence_count == 0:
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "问题出现",
                    "标签": "证据不足",
                    "说明": "讨论已经推进数轮，但仍未出现明确案例、数据或具体情境支撑。",
                }
            )

        # 问题 3：观点单一
        if index >= 5 and support_count >= 2 and opposition_count == 0:
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "问题出现",
                    "标签": "观点单一",
                    "说明": "讨论中已有多个同向观点，但尚未出现反方或补充性观点。",
                }
            )

        # 问题 4：结论不清
        if index >= len(parsed_lines) - 1 and len(parsed_lines) >= 6 and conclusion_count == 0:
            timeline.append(
                {
                    "轮次": index,
                    "成员": speaker,
                    "发言摘录": content,
                    "事件类型": "问题出现",
                    "标签": "结论不清",
                    "说明": "讨论接近结束，但尚未出现明显总结性表达。",
                }
            )

        # 问题 5：参与不均衡
        total_so_far = sum(speaker_counter.values())
        if total_so_far >= 5:
            dominant_speaker, dominant_count = speaker_counter.most_common(1)[0]
            ratio = dominant_count / total_so_far
            if ratio > 0.5 and speaker == dominant_speaker:
                timeline.append(
                    {
                        "轮次": index,
                        "成员": speaker,
                        "发言摘录": content,
                        "事件类型": "问题出现",
                        "标签": "参与不均衡",
                        "说明": f"{dominant_speaker} 成员截至本轮发言占比超过 50%，讨论存在发言集中风险。",
                    }
                )

        # 问题 6：可能跑题
        if topic_keywords and index >= 4:
            previous_text = " ".join([line.get("content", "") for line in parsed_lines[:index]])
            topic_hit_count = sum(previous_text.count(keyword) for keyword in topic_keywords)

            if topic_hit_count == 0:
                timeline.append(
                    {
                        "轮次": index,
                        "成员": speaker,
                        "发言摘录": content,
                        "事件类型": "问题出现",
                        "标签": "可能跑题",
                        "说明": "讨论已经推进数轮，但主题关键词出现较少，存在偏离主题的风险。",
                    }
                )

    # 去重：避免同一问题在连续多轮反复刷屏
    deduped_timeline = []
    seen_problem_labels = set()

    for event in timeline:
        if event["事件类型"] == "问题出现":
            key = event["标签"]
            if key in seen_problem_labels:
                continue
            seen_problem_labels.add(key)

        deduped_timeline.append(event)

    return deduped_timeline


def generate_booster_prompts(
    diagnostics: List[Dict[str, Any]],
    participation_summary: Dict[str, Any],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
) -> List[Dict[str, str]]:
    """
    根据诊断问题生成 1-3 条助推提示。
    """
    prompts: List[Dict[str, str]] = []

    problem_names = [d["问题"] for d in diagnostics if d.get("是否存在")]

    if "可能跑题" in problem_names:
        prompts.append(
            {
                "类型": "聚焦提示",
                "提示": "请回到讨论主题，重新确认：你们当前这句话是在回答主题问题，还是在讨论相关但偏离的问题？",
            }
        )

    if "证据不足" in problem_names:
        prompts.append(
            {
                "类型": "证据提示",
                "提示": "你们已经提出了判断，但目前缺少具体支撑。能否补充一个课堂学习、作业完成或真实使用 AI 的案例？",
            }
        )

    if "观点单一" in problem_names or "过早共识" in problem_names:
        prompts.append(
            {
                "类型": "反方提示",
                "提示": "目前讨论较快形成一致意见。请尝试提出一个相反观点：在什么情况下，你们刚才的结论可能不成立？",
            }
        )

    if "参与不均衡" in problem_names:
        silent_members = participation_summary.get("silent_members", [])
        if silent_members:
            target = silent_members[0]
        else:
            target = "发言较少的成员"

        prompts.append(
            {
                "类型": "参与提示",
                "提示": f"当前参与度不够均衡，建议主持人邀请 {target} 补充一个不同角度或一个具体例子。",
            }
        )

    if "结论不清" in problem_names:
        prompts.append(
            {
                "类型": "总结提示",
                "提示": "请用一句话完成小组结论：我们认为……，理由有两点……，同时需要注意……",
            }
        )

    if not prompts:
        prompts.append(
            {
                "类型": "深化提示",
                "提示": "当前讨论结构较完整。下一步可以进一步比较不同观点的适用条件，提升结论的准确性。",
            }
        )

    return prompts[:3]


def generate_realtime_booster_prompt(
    action_type: str,
    topic: str,
    parsed_lines: List[Dict[str, str]],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
    stuck_status: Dict[str, Any],
) -> Dict[str, str]:
    """
    根据实时按钮生成本地助推提示。
    """
    topic_text = topic or "当前讨论主题"

    if action_type == "opposition":
        return {
            "类型": "反方检验提示",
            "提示": f"请围绕“{topic_text}”提出一个相反角度：如果刚才的观点不成立，可能是因为什么？请从条件、对象或使用方式上找一个例外情况。",
        }

    if action_type == "evidence":
        return {
            "类型": "证据补充提示",
            "提示": "请补充一个具体证据：可以是课堂学习中的真实场景、一次作业经历、一个数据现象，或一个可观察的案例。不要只说态度，要说明“为什么”。",
        }

    if action_type == "summary":
        return {
            "类型": "阶段总结提示",
            "提示": "请尝试用这个句式总结当前阶段：我们目前形成的观点是……；支持理由有……；仍需确认的问题是……。",
        }

    if action_type == "focus":
        return {
            "类型": "聚焦提示",
            "提示": f"请重新回到主题“{topic_text}”。你们现在需要判断：刚才的讨论内容是否直接回应了主题？如果没有，请用一句话把讨论拉回主题。",
        }

    if stuck_status.get("stuck_level") == "明显卡住":
        return {
            "类型": "破冰提示",
            "提示": "当前讨论出现明显停滞。请每位成员用一句话完成：我同意/不同意刚才观点，因为……。主持人先邀请发言最少的成员开始。",
        }

    if "证据" in " ".join(stuck_status.get("reasons", [])):
        return {
            "类型": "证据提示",
            "提示": "你们目前更像是在表达判断，还缺少支撑。请补充一个“具体场景”：谁在什么情况下使用 AI，产生了什么学习结果？",
        }

    if "共识" in " ".join(stuck_status.get("reasons", [])):
        return {
            "类型": "反方提示",
            "提示": "你们已经较快达成一致。请暂时不要继续附和，尝试提出一个反例：什么情况下 AI 不会削弱独立思考？",
        }

    return {
        "类型": "思路推进提示",
        "提示": "请从三个方向继续推进：补充一个理由、提出一个反方观点、举出一个具体案例。任选一个方向继续发言即可。",
    }


def score_discussion(
    topic: str,
    parsed_lines: List[Dict[str, str]],
    viewpoint_wall: Dict[str, List[Dict[str, str]]],
    participation_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    讨论质量评分。
    """
    full_text = " ".join([item["content"] for item in parsed_lines])
    topic_keywords = get_topic_keywords(topic)
    topic_hit_count = sum(full_text.count(keyword) for keyword in topic_keywords)

    support_count = len(viewpoint_wall.get("支持观点", []))
    opposition_count = len(viewpoint_wall.get("反对观点", []))
    evidence_count = len(viewpoint_wall.get("证据材料", []))
    question_count = len(viewpoint_wall.get("疑问问题", []))

    total_count = participation_summary.get("total_count", 0)
    active_speakers = participation_summary.get("active_speakers", 0)
    imbalance = participation_summary.get("imbalance", False)
    silent_members = participation_summary.get("silent_members", [])

    conclusion_count = sum(full_text.count(keyword) for keyword in CONCLUSION_KEYWORDS)

    if not topic_keywords:
        focus_score = 14
        focus_reason = "未输入明确主题，系统按一般讨论文本评分。"
    elif topic_hit_count >= 3:
        focus_score = 20
        focus_reason = "讨论中多次出现主题相关关键词，聚焦度较高。"
    elif topic_hit_count >= 1:
        focus_score = 15
        focus_reason = "讨论中出现主题相关关键词，但聚焦程度仍可加强。"
    else:
        focus_score = 8
        focus_reason = "讨论文本中几乎没有出现主题关键词，存在偏题风险。"

    if support_count >= 2 and opposition_count >= 1:
        viewpoint_score = 20
        viewpoint_reason = "既有正向观点，也有反向或补充观点。"
    elif support_count >= 2:
        viewpoint_score = 15
        viewpoint_reason = "已有多个观点，但反方检验不足。"
    elif support_count >= 1:
        viewpoint_score = 10
        viewpoint_reason = "观点数量较少，需要进一步展开。"
    else:
        viewpoint_score = 6
        viewpoint_reason = "未识别到清晰观点。"

    if evidence_count >= 3:
        evidence_score = 20
        evidence_reason = "证据、案例或理由较充分。"
    elif evidence_count == 2:
        evidence_score = 16
        evidence_reason = "已有一定证据，但仍可补充更具体材料。"
    elif evidence_count == 1:
        evidence_score = 10
        evidence_reason = "仅有少量证据，支撑力度不足。"
    else:
        evidence_score = 6
        evidence_reason = "缺少案例、数据或理由支撑。"

    if total_count == 0:
        collaboration_score = 0
        collaboration_reason = "尚未输入有效讨论文本。"
    elif not silent_members and not imbalance and active_speakers >= 3:
        collaboration_score = 20
        collaboration_reason = "多数成员均有发言，参与较均衡。"
    elif not silent_members and not imbalance:
        collaboration_score = 16
        collaboration_reason = "成员均有参与，但发言轮次仍可增加。"
    elif imbalance:
        collaboration_score = 10
        collaboration_reason = "存在单一成员发言占比较高的问题。"
    else:
        collaboration_score = 8
        collaboration_reason = "存在未发言成员，协作参与不足。"

    if conclusion_count >= 2:
        conclusion_score = 20
        conclusion_reason = "讨论中有较清楚的总结性表达。"
    elif conclusion_count == 1:
        conclusion_score = 15
        conclusion_reason = "已有初步结论，但还可以更完整地回应主题。"
    else:
        conclusion_score = 8
        conclusion_reason = "缺少明确总结性表达，结论不够清晰。"

    items = [
        {"维度": "主题聚焦度", "分数": focus_score, "扣分理由": focus_reason},
        {"维度": "观点丰富度", "分数": viewpoint_score, "扣分理由": viewpoint_reason},
        {"维度": "证据充分度", "分数": evidence_score, "扣分理由": evidence_reason},
        {"维度": "协作参与度", "分数": collaboration_score, "扣分理由": collaboration_reason},
        {"维度": "结论完整度", "分数": conclusion_score, "扣分理由": conclusion_reason},
    ]

    total_score = sum(item["分数"] for item in items)

    return {
        "items": items,
        "total_score": total_score,
        "detail": {
            "support_count": support_count,
            "opposition_count": opposition_count,
            "evidence_count": evidence_count,
            "question_count": question_count,
            "topic_hit_count": topic_hit_count,
        },
    }


def analyze_locally(
    discussion_text: str,
    topic: str,
    members: List[str],
) -> Dict[str, Any]:
    """
    本地规则分析总入口。
    """
    parsed_lines = parse_discussion_lines(discussion_text)

    participation_df, participation_summary = calculate_participation(parsed_lines, members, topic)
    participation_suggestions = build_participation_suggestions(participation_summary)
    viewpoint_wall = extract_viewpoint_wall(parsed_lines)

    diagnostics = diagnose_discussion(
        topic=topic,
        parsed_lines=parsed_lines,
        viewpoint_wall=viewpoint_wall,
        participation_summary=participation_summary,
    )

    booster_prompts = generate_booster_prompts(
        diagnostics=diagnostics,
        participation_summary=participation_summary,
        viewpoint_wall=viewpoint_wall,
    )

    stuck_status = detect_discussion_stuck(
        parsed_lines=parsed_lines,
        viewpoint_wall=viewpoint_wall,
        participation_summary=participation_summary,
    )

    timeline = build_discussion_timeline(
        parsed_lines=parsed_lines,
        topic=topic,
    )

    score = score_discussion(
        topic=topic,
        parsed_lines=parsed_lines,
        viewpoint_wall=viewpoint_wall,
        participation_summary=participation_summary,
    )

    return {
        "analysis_source": "local_rules",
        "llm_error": "",
        "parsed_lines": parsed_lines,
        "participation_df": participation_df,
        "participation_summary": participation_summary,
        "participation_suggestions": participation_suggestions,
        "viewpoint_wall": viewpoint_wall,
        "diagnostics": diagnostics,
        "booster_prompts": booster_prompts,
        "stuck_status": stuck_status,
        "timeline": timeline,
        "score": score,
    }


def build_deepseek_prompt(
    discussion_text: str,
    topic: str,
    members: List[str],
    local_result: Dict[str, Any],
) -> str:
    """
    构造 DeepSeek 分析提示词。
    """
    local_summary = {
        "participation_summary": local_result.get("participation_summary", {}),
        "local_viewpoint_wall": local_result.get("viewpoint_wall", {}),
        "local_diagnostics": local_result.get("diagnostics", {}),
        "local_stuck_status": local_result.get("stuck_status", {}),
        "local_timeline": local_result.get("timeline", {}),
        "local_score": local_result.get("score", {}),
    }

    return f"""
你是 DiscussPilot 小组讨论助推器智能体。你的任务不是替学生完成答案，而是分析课堂小组讨论过程质量，并在学习者卡住时提供继续思考的方向。

请严格根据以下讨论主题、小组成员、讨论文本和本地统计结果进行分析。

【讨论主题】
{topic}

【小组成员】
{members}

【讨论文本】
{discussion_text}

【本地规则分析结果，供参考】
{json.dumps(local_summary, ensure_ascii=False, indent=2)}

请只输出一个合法 JSON，不要输出 Markdown，不要解释，不要包裹代码块。

JSON 格式必须严格如下：

{{
  "viewpoint_wall": {{
    "支持观点": [
      {{"成员": "A", "内容": "……"}}
    ],
    "反对观点": [
      {{"成员": "C", "内容": "……"}}
    ],
    "证据材料": [
      {{"成员": "B", "内容": "……"}}
    ],
    "疑问问题": [
      {{"成员": "A", "内容": "……"}}
    ],
    "待确认内容": [
      {{"成员": "D", "内容": "……"}}
    ]
  }},
  "diagnostics": [
    {{
      "问题": "可能跑题",
      "是否存在": false,
      "说明": "……"
    }},
    {{
      "问题": "观点单一",
      "是否存在": false,
      "说明": "……"
    }},
    {{
      "问题": "证据不足",
      "是否存在": true,
      "说明": "……"
    }},
    {{
      "问题": "逻辑跳跃",
      "是否存在": false,
      "说明": "……"
    }},
    {{
      "问题": "过早共识",
      "是否存在": false,
      "说明": "……"
    }},
    {{
      "问题": "参与不均衡",
      "是否存在": false,
      "说明": "……"
    }},
    {{
      "问题": "结论不清",
      "是否存在": false,
      "说明": "……"
    }}
  ],
  "booster_prompts": [
    {{
      "类型": "证据提示",
      "提示": "……"
    }},
    {{
      "类型": "反方提示",
      "提示": "……"
    }},
    {{
      "类型": "总结提示",
      "提示": "……"
    }}
  ],
  "stuck_status": {{
    "stuck_level": "正常推进",
    "risk_score": 0,
    "reasons": ["……"],
    "next_action": "……",
    "triggered": false
  }},
  "timeline": [
    {{
      "轮次": 1,
      "成员": "A",
      "发言摘录": "……",
      "事件类型": "观点提出",
      "标签": "支持观点",
      "说明": "……"
    }},
    {{
      "轮次": 5,
      "成员": "B",
      "发言摘录": "……",
      "事件类型": "问题出现",
      "标签": "过早共识",
      "说明": "……"
    }}
  ],
  "score": {{
    "items": [
      {{
        "维度": "主题聚焦度",
        "分数": 18,
        "扣分理由": "……"
      }},
      {{
        "维度": "观点丰富度",
        "分数": 16,
        "扣分理由": "……"
      }},
      {{
        "维度": "证据充分度",
        "分数": 14,
        "扣分理由": "……"
      }},
      {{
        "维度": "协作参与度",
        "分数": 18,
        "扣分理由": "……"
      }},
      {{
        "维度": "结论完整度",
        "分数": 17,
        "扣分理由": "……"
      }}
    ],
    "total_score": 83,
    "detail": {{
      "support_count": 0,
      "opposition_count": 0,
      "evidence_count": 0,
      "question_count": 0,
      "topic_hit_count": 0
    }}
  }}
}}

要求：
1. 五个评分维度每项最高 20 分，总分最高 100 分。
2. booster_prompts 只输出 1-3 条。
3. 诊断问题必须保留七类：可能跑题、观点单一、证据不足、逻辑跳跃、过早共识、参与不均衡、结论不清。
4. stuck_status 用于实时讨论状态判断，必须判断是否卡住。
5. timeline 只标注两类事件：观点提出、问题出现。
6. timeline 不要标注所有发言，只标注关键观点和关键问题。
7. timeline 中的问题类型只允许使用：可能跑题、观点单一、证据不足、逻辑跳跃、过早共识、参与不均衡、结论不清。
8. timeline 的“轮次”必须对应具体发言轮次，表示该事件在第几轮发言之后出现。
9. 不要直接替学生完成最终答案，只提供推进讨论的思路。
10. 输出必须是合法 JSON。
"""


def build_deepseek_realtime_prompt(
    action_type: str,
    topic: str,
    members: List[str],
    discussion_text: str,
    local_result: Dict[str, Any],
) -> str:
    """
    构造 DeepSeek 实时助推提示词。
    """
    return f"""
你是 DiscussPilot 实时讨论助推智能体。你不是替学生完成答案，而是在他们讨论卡住时提供下一步思考方向。

【讨论主题】
{topic}

【成员】
{members}

【当前讨论记录】
{discussion_text}

【系统检测状态】
{json.dumps(local_result.get("stuck_status", {}), ensure_ascii=False, indent=2)}

【当前观点墙】
{json.dumps(local_result.get("viewpoint_wall", {}), ensure_ascii=False, indent=2)}

【用户请求的助推类型】
{action_type}

请只输出一个合法 JSON，不要输出 Markdown，不要代码块。

JSON 格式如下：
{{
  "类型": "证据提示 / 反方提示 / 聚焦提示 / 总结提示 / 破冰提示 / 思路推进提示",
  "提示": "一句可直接给学生看的讨论推进提示。"
}}

要求：
1. 提示要短，适合课堂现场直接使用。
2. 不要直接给最终答案。
3. 要让学生继续思考。
4. 如果是 stuck，要帮助他们破冰。
5. 如果是 opposition，要引导他们提出反方观点。
6. 如果是 evidence，要引导他们补充案例、数据或具体场景。
7. 如果是 summary，要引导他们形成阶段性总结。
"""


def safe_load_json_from_llm(content: str) -> Dict[str, Any]:
    """
    尝试从 LLM 输出中解析 JSON。
    """
    if not content:
        raise ValueError("DeepSeek 返回内容为空。")

    text = content.strip()

    if text.startswith("```"):
        text = re.sub(r"^```json\s*", "", text)
        text = re.sub(r"^```\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    return json.loads(text)


def normalize_llm_result(
    llm_data: Dict[str, Any],
    local_result: Dict[str, Any],
) -> Dict[str, Any]:
    """
    校验并合并 DeepSeek 输出。
    """
    result = dict(local_result)

    if isinstance(llm_data.get("viewpoint_wall"), dict):
        result["viewpoint_wall"] = llm_data["viewpoint_wall"]

    if isinstance(llm_data.get("diagnostics"), list):
        result["diagnostics"] = llm_data["diagnostics"]

    if isinstance(llm_data.get("booster_prompts"), list):
        result["booster_prompts"] = llm_data["booster_prompts"][:3]

    if isinstance(llm_data.get("stuck_status"), dict):
        result["stuck_status"] = llm_data["stuck_status"]

    if isinstance(llm_data.get("timeline"), list):
        result["timeline"] = llm_data["timeline"]

    if isinstance(llm_data.get("score"), dict):
        score = llm_data["score"]
        if "items" in score and "total_score" in score:
            result["score"] = score

    result["analysis_source"] = "deepseek"
    result["llm_error"] = ""

    return result


def call_deepseek_api(
    discussion_text: str,
    topic: str,
    members: List[str],
    api_key: str,
    model: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
    temperature: float = 0.2,
) -> Dict[str, Any]:
    """
    调用 DeepSeek API。
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("缺少 openai 依赖，请先运行：pip install openai") from exc

    local_result = analyze_locally(discussion_text, topic, members)
    user_prompt = build_deepseek_prompt(discussion_text, topic, members, local_result)

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
    )

    messages = [
        {
            "role": "system",
            "content": "你是一个课堂小组讨论过程分析智能体。请严格输出合法 JSON。",
        },
        {
            "role": "user",
            "content": user_prompt,
        },
    ]

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )
    except Exception:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

    content = response.choices[0].message.content
    llm_data = safe_load_json_from_llm(content)

    return normalize_llm_result(llm_data, local_result)


def generate_realtime_booster_with_llm(
    action_type: str,
    discussion_text: str,
    topic: str,
    members: List[str],
    api_key: str | None = None,
    model: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
) -> Dict[str, str]:
    """
    实时助推提示总入口。

    没有 API Key：使用本地规则。
    有 API Key：优先调用 DeepSeek。
    失败：回退本地规则。
    """
    local_result = analyze_locally(discussion_text, topic, members)

    local_prompt = generate_realtime_booster_prompt(
        action_type=action_type,
        topic=topic,
        parsed_lines=local_result["parsed_lines"],
        viewpoint_wall=local_result["viewpoint_wall"],
        stuck_status=local_result["stuck_status"],
    )

    if not api_key:
        local_prompt["来源"] = "local_rules"
        return local_prompt

    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )

        user_prompt = build_deepseek_realtime_prompt(
            action_type=action_type,
            topic=topic,
            members=members,
            discussion_text=discussion_text,
            local_result=local_result,
        )

        messages = [
            {
                "role": "system",
                "content": "你是一个课堂实时讨论助推智能体。请严格输出合法 JSON。",
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                response_format={"type": "json_object"},
            )
        except Exception:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
            )

        content = response.choices[0].message.content
        data = safe_load_json_from_llm(content)

        if not isinstance(data, dict) or "提示" not in data:
            raise ValueError("DeepSeek 返回格式不符合要求。")

        data["来源"] = "deepseek"
        return data

    except Exception as exc:
        local_prompt["来源"] = "local_rules_fallback"
        local_prompt["错误"] = str(exc)
        return local_prompt


def analyze_with_llm(
    discussion_text: str,
    topic: str,
    api_key: str | None = None,
    members: List[str] | None = None,
    model: str = "deepseek-chat",
    base_url: str = "https://api.deepseek.com",
) -> Dict[str, Any]:
    """
    分析总入口。

    逻辑：
    1. 没有 API Key：使用本地规则分析。
    2. 有 API Key：优先调用 DeepSeek。
    3. DeepSeek 调用失败：自动回退本地规则，并记录错误信息。
    """
    if members is None:
        members = ["A", "B", "C", "D"]

    if not api_key:
        return analyze_locally(discussion_text, topic, members)

    try:
        return call_deepseek_api(
            discussion_text=discussion_text,
            topic=topic,
            members=members,
            api_key=api_key,
            model=model,
            base_url=base_url,
        )
    except Exception as exc:
        fallback = analyze_locally(discussion_text, topic, members)
        fallback["analysis_source"] = "local_rules_fallback"
        fallback["llm_error"] = str(exc)
        return fallback
