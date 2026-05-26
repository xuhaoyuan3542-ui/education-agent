# -*- coding: utf-8 -*-
"""
utils.py
DiscussPilot 项目通用工具函数。

包含：
1. 成员解析
2. 角色分配
3. 阶段安排生成
4. 示例文本读取
5. JSON 序列化辅助
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any


DEFAULT_MEMBERS = ["A", "B", "C", "D"]

ROLE_POOL = [
    {
        "role": "主持人",
        "description": "控制讨论节奏，避免跑题，适时邀请低参与成员发言。",
    },
    {
        "role": "记录员",
        "description": "记录核心观点、分歧点、证据材料和最终结论。",
    },
    {
        "role": "证据员",
        "description": "补充案例、数据、研究材料或课堂情境。",
    },
    {
        "role": "反方观察员",
        "description": "提出不同观点，防止过早共识，帮助小组检验结论。",
    },
    {
        "role": "总结员",
        "description": "整理最终结论，检查是否回应讨论主题和产出要求。",
    },
]


def parse_members(member_text: str | None) -> List[str]:
    """
    解析成员输入。

    支持：
    - A,B,C,D
    - A，B，C，D
    - A B C D
    - 换行输入

    如果为空，默认返回 A、B、C、D。
    """
    if not member_text or not member_text.strip():
        return DEFAULT_MEMBERS.copy()

    normalized = (
        member_text.replace("，", ",")
        .replace("、", ",")
        .replace("；", ",")
        .replace(";", ",")
        .replace("\n", ",")
        .replace("\t", ",")
    )

    parts = []
    for item in normalized.split(","):
        item = item.strip()
        if item:
            parts.append(item)

    # 如果用户用空格分隔，例如 A B C D
    if len(parts) == 1 and " " in parts[0]:
        parts = [x.strip() for x in parts[0].split(" ") if x.strip()]

    # 去重但保持顺序
    seen = set()
    result = []
    for name in parts:
        if name not in seen:
            result.append(name)
            seen.add(name)

    return result or DEFAULT_MEMBERS.copy()


def assign_roles(members: List[str]) -> List[Dict[str, str]]:
    """
    根据成员数量自动分配角色。

    规则：
    - 成员少于角色数量：一人可能承担多个角色。
    - 成员等于角色数量：一人一个核心角色。
    - 成员多于角色数量：前五人分配核心角色，之后为参与者。
    """
    if not members:
        members = DEFAULT_MEMBERS.copy()

    assignments: List[Dict[str, str]] = []

    if len(members) < len(ROLE_POOL):
        for index, role_info in enumerate(ROLE_POOL):
            member = members[index % len(members)]
            assignments.append(
                {
                    "成员": member,
                    "角色": role_info["role"],
                    "职责说明": role_info["description"],
                }
            )
    else:
        for index, member in enumerate(members):
            if index < len(ROLE_POOL):
                role_info = ROLE_POOL[index]
                role_name = role_info["role"]
                description = role_info["description"]
            else:
                role_name = "参与者"
                description = "围绕主题积极表达观点，回应他人意见，补充问题与材料。"

            assignments.append(
                {
                    "成员": member,
                    "角色": role_name,
                    "职责说明": description,
                }
            )

    return assignments


def generate_stage_plan(duration_minutes: int) -> List[Dict[str, str]]:
    """
    根据讨论时长生成阶段安排。

    默认分为五个阶段：
    1. 观点表达
    2. 分歧整理
    3. 证据补充
    4. 反方检验
    5. 结论形成
    """
    try:
        duration = int(duration_minutes)
    except (TypeError, ValueError):
        duration = 15

    duration = max(duration, 5)

    # 使用比例切分，兼容不同讨论时长
    p1 = round(duration * 0.27)
    p2 = round(duration * 0.47)
    p3 = round(duration * 0.73)
    p4 = round(duration * 0.87)

    boundaries = [0, p1, p2, p3, p4, duration]

    # 防止四舍五入导致阶段重叠或倒退
    for i in range(1, len(boundaries)):
        if boundaries[i] <= boundaries[i - 1]:
            boundaries[i] = boundaries[i - 1] + 1

    if boundaries[-1] > duration:
        boundaries[-1] = duration

    stages = [
        {
            "阶段": "观点表达阶段",
            "时间": f"{boundaries[0]}-{boundaries[1]}分钟",
            "任务": "每位成员先表达初步判断，避免一开始就急于形成统一结论。",
        },
        {
            "阶段": "分歧整理阶段",
            "时间": f"{boundaries[1]}-{boundaries[2]}分钟",
            "任务": "记录相同点与不同点，明确争议焦点。",
        },
        {
            "阶段": "证据补充阶段",
            "时间": f"{boundaries[2]}-{boundaries[3]}分钟",
            "任务": "补充案例、数据、课堂情境或已有材料，支撑观点。",
        },
        {
            "阶段": "反方检验阶段",
            "时间": f"{boundaries[3]}-{boundaries[4]}分钟",
            "任务": "主动提出反方观点，检查结论是否过于单一。",
        },
        {
            "阶段": "结论形成阶段",
            "时间": f"{boundaries[4]}-{boundaries[5]}分钟",
            "任务": "形成小组结论，确认是否满足最终产出要求。",
        },
    ]

    return stages


def generate_task_goal(topic: str, output_requirement: str) -> str:
    """
    根据讨论主题和最终产出要求生成讨论目标。
    """
    topic_text = topic.strip() if topic and topic.strip() else "未命名讨论主题"
    output_text = (
        output_requirement.strip()
        if output_requirement and output_requirement.strip()
        else "形成小组观点，并给出理由。"
    )

    return f"围绕“{topic_text}”展开小组讨论，经过观点表达、分歧整理、证据补充和反方检验，最终完成：{output_text}"


def load_sample_text() -> str:
    """
    读取 sample_data/sample_discussion.txt 示例文本。
    """
    current_dir = Path(__file__).resolve().parent
    sample_path = current_dir / "sample_data" / "sample_discussion.txt"

    if not sample_path.exists():
        return ""

    return sample_path.read_text(encoding="utf-8")


def to_json_download(data: Dict[str, Any]) -> str:
    """
    将讨论数据转为可下载 JSON 字符串。
    """
    return json.dumps(data, ensure_ascii=False, indent=2)


def safe_int(value: Any, default: int = 15) -> int:
    """
    安全转换整数。
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
