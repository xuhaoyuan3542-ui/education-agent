# -*- coding: utf-8 -*-
"""
app.py
思跃：实时小组讨论助推器智能体

运行命令：
streamlit run app.py
"""

from __future__ import annotations

from collections import Counter

import pandas as pd
import streamlit as st
import plotly.express as px

from analyzer import (
    analyze_with_llm,
    analyze_locally,
    generate_realtime_booster_with_llm,
)
from report_generator import generate_markdown_report, generate_teacher_review
from utils import (
    parse_members,
    assign_roles,
    generate_stage_plan,
    generate_task_goal,
    load_sample_text,
    to_json_download,
    safe_int,
)


st.set_page_config(
    page_title="思跃-实时小组讨论助推器智能体",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """
    初始化 Streamlit Session State。
    """
    defaults = {
        "topic": "生成式AI是否会削弱学生的独立思考能力？",
        "members_text": "A,B,C,D",
        "duration": 15,
        "output_requirement": "形成小组观点，提出2个论据和1个反方观点",
        "task_created": False,
        "discussion_text": "",
        "realtime_discussion_lines": [],
        "discussion_marks": [],
        "teacher_groups": {},
        "realtime_input": "",
        "realtime_analysis_result": None,
        "realtime_booster_cards": [],
        "current_stage_index": 0,
        "analysis_result": None,
        "markdown_report": "",
        "api_key": "",
        "deepseek_model": "deepseek-chat",
        "deepseek_base_url": "https://api.deepseek.com",
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_realtime_discussion_text() -> str:
    """
    将实时讨论记录转换为标准讨论文本。
    """
    lines = []
    for item in st.session_state.realtime_discussion_lines:
        speaker = item.get("speaker", "未知")
        content = item.get("content", "")
        if content:
            lines.append(f"{speaker}：{content}")
    return "\n".join(lines)


def sync_realtime_to_batch_text() -> None:
    """
    将实时讨论文本同步到批量分析文本框。
    """
    text = get_realtime_discussion_text()
    st.session_state.discussion_text = text


def refresh_realtime_analysis(topic: str, members: list[str]) -> None:
    """
    同步实时讨论文本并刷新本地分析结果。
    """
    sync_realtime_to_batch_text()
    discussion_text = get_realtime_discussion_text()
    if discussion_text.strip():
        st.session_state.realtime_analysis_result = analyze_locally(
            discussion_text=discussion_text,
            topic=topic,
            members=members,
        )
    else:
        st.session_state.realtime_analysis_result = None


def clamp_stage_index(stage_count: int) -> None:
    """
    保证当前阶段索引始终落在阶段列表范围内。
    """
    if stage_count <= 0:
        st.session_state.current_stage_index = 0
        return

    current = int(st.session_state.get("current_stage_index", 0))
    st.session_state.current_stage_index = min(max(current, 0), stage_count - 1)


def render_stage_progress(settings: dict, compact: bool = False, key_prefix: str = "stage") -> None:
    """
    渲染可手动控制的讨论阶段进度。
    """
    stage_plan = generate_stage_plan(settings["duration"])
    clamp_stage_index(len(stage_plan))
    current_index = st.session_state.current_stage_index
    current_stage = stage_plan[current_index]

    st.markdown("### 讨论阶段进度")
    progress = (current_index + 1) / len(stage_plan)
    st.progress(progress)
    st.info(
        f"当前阶段：{current_stage['阶段']}｜{current_stage['时间']}\n\n"
        f"阶段任务：{current_stage['任务']}"
    )

    if compact:
        col_prev, col_next = st.columns(2)
    else:
        col_prev, col_select, col_next = st.columns([1, 2, 1])

    with col_prev:
        if st.button(
            "上一阶段",
            key=f"{key_prefix}_prev",
            use_container_width=True,
            disabled=current_index == 0,
        ):
            st.session_state.current_stage_index = max(current_index - 1, 0)
            st.rerun()

    if not compact:
        with col_select:
            selected_stage = st.selectbox(
                "手动切换阶段",
                options=list(range(len(stage_plan))),
                format_func=lambda i: stage_plan[i]["阶段"],
                index=current_index,
                key=f"{key_prefix}_select_{current_index}",
            )
            if selected_stage != current_index:
                st.session_state.current_stage_index = selected_stage
                st.rerun()

    with col_next:
        if st.button(
            "下一阶段",
            key=f"{key_prefix}_next",
            use_container_width=True,
            disabled=current_index >= len(stage_plan) - 1,
        ):
            st.session_state.current_stage_index = min(current_index + 1, len(stage_plan) - 1)
            st.rerun()


def recommend_booster_action(result: dict) -> tuple[str, str]:
    """
    根据实时分析结果推荐最适合的助推按钮。
    """
    stuck_status = result.get("stuck_status", {})
    reasons_text = " ".join(stuck_status.get("reasons", []))
    viewpoint_wall = result.get("viewpoint_wall", {})
    diagnostics = result.get("diagnostics", [])
    problem_names = [item.get("问题") for item in diagnostics if item.get("是否存在")]

    if stuck_status.get("stuck_level") == "明显卡住":
        return "stuck", "系统检测到讨论明显停滞，建议先用破冰提示让每位成员重新开口。"
    if "可能跑题" in problem_names:
        return "focus", "系统检测到主题聚焦不足，建议先把讨论拉回原题。"
    if "证据" in reasons_text or "证据不足" in problem_names or not viewpoint_wall.get("证据材料"):
        return "evidence", "当前证据材料偏少，建议生成证据案例提示。"
    if "共识" in reasons_text or "观点单一" in problem_names or not viewpoint_wall.get("反对观点"):
        return "opposition", "当前反方或补充观点不足，建议生成反方观点提示。"
    if "结论不清" in problem_names:
        return "summary", "当前结论表达还不够清楚，建议生成阶段总结提示。"
    return "summary", "当前讨论推进正常，建议做一次阶段性总结，沉淀已有观点。"


def get_discussion_mark_text() -> str:
    """
    将课堂打点合成为简短文本，供助推提示使用。
    """
    lines = []
    for index, mark in enumerate(st.session_state.discussion_marks, start=1):
        speakers = "、".join(mark.get("speakers", [])) or "小组"
        events = "、".join(mark.get("events", [])) or "讨论推进"
        stage = mark.get("stage", "未标记阶段")
        note = mark.get("note", "").strip()
        content = f"{stage}中，{speakers}出现了{events}。"
        if note:
            content += f"备注：{note}"
        lines.append(f"打点{index}：{content}")
    return "\n".join(lines)


def analyze_discussion_marks(members: list[str]) -> dict:
    """
    基于低负担打点分析课堂讨论状态。
    """
    return analyze_marks(st.session_state.discussion_marks, members)


def analyze_marks(marks: list[dict], members: list[str]) -> dict:
    """
    分析任意小组的打点数据。
    """
    speaker_counter: Counter[str] = Counter()
    event_counter: Counter[str] = Counter()

    for mark in marks:
        for speaker in mark.get("speakers", []):
            speaker_counter[speaker] += 1
        for event in mark.get("events", []):
            event_counter[event] += 1

    active_members = [member for member in members if speaker_counter.get(member, 0) > 0]
    silent_members = [member for member in members if speaker_counter.get(member, 0) == 0]

    reasons: list[str] = []
    if not marks:
        return {
            "status": "尚未打点",
            "risk_score": 0,
            "reasons": ["还没有课堂打点记录。"],
            "next_action": "请先记录本轮参与成员和讨论事件。",
            "recommended_action": "stuck",
            "recommendation_reason": "当前缺少课堂状态信号，建议先完成一次打点。",
            "active_members": active_members,
            "silent_members": silent_members,
            "event_counter": event_counter,
        }

    last_events = set(marks[-1].get("events", []))
    if "卡住" in last_events:
        reasons.append("最近一次打点标记了讨论卡住。")
    if "跑题" in last_events:
        reasons.append("最近一次打点标记了偏离主题。")
    if len(marks) >= 2 and event_counter.get("证据", 0) == 0:
        reasons.append("已经有多次打点，但还没有证据信号。")
    if len(marks) >= 3 and event_counter.get("反方", 0) == 0:
        reasons.append("讨论已经推进，但还没有反方或补充观点信号。")
    if len(marks) >= 4 and event_counter.get("总结", 0) == 0:
        reasons.append("讨论已经推进多轮，但还没有阶段总结信号。")
    if silent_members:
        reasons.append(f"{'、'.join(silent_members)} 暂未被打点为参与发言。")

    if "跑题" in last_events:
        recommended_action = "focus"
        recommendation_reason = "最近打点显示偏离主题，建议先生成聚焦提示。"
    elif "卡住" in last_events:
        recommended_action = "stuck"
        recommendation_reason = "最近打点显示讨论卡住，建议先生成破冰提示。"
    elif event_counter.get("证据", 0) == 0:
        recommended_action = "evidence"
        recommendation_reason = "当前还没有证据打点，建议补充案例、数据或具体情境。"
    elif event_counter.get("反方", 0) == 0:
        recommended_action = "opposition"
        recommendation_reason = "当前还没有反方打点，建议引导小组做反方检验。"
    elif event_counter.get("总结", 0) == 0:
        recommended_action = "summary"
        recommendation_reason = "当前还没有总结打点，建议做阶段性收束。"
    else:
        recommended_action = "summary"
        recommendation_reason = "打点信号较完整，建议沉淀阶段性结论。"

    risk_score = len(reasons)
    if risk_score == 0:
        status = "正常推进"
        reasons = ["打点信号显示讨论正在推进。"]
        next_action = "可以继续围绕当前阶段补充观点、证据和反方检验。"
    elif risk_score <= 2:
        status = "需要关注"
        next_action = recommendation_reason
    else:
        status = "需要助推"
        next_action = recommendation_reason

    return {
        "status": status,
        "risk_score": risk_score,
        "reasons": reasons,
        "next_action": next_action,
        "recommended_action": recommended_action,
        "recommendation_reason": recommendation_reason,
        "active_members": active_members,
        "silent_members": silent_members,
        "event_counter": event_counter,
    }


def render_marking_status(settings: dict, members: list[str]) -> None:
    """
    渲染课堂打点模式的状态面板。
    """
    mark_result = analyze_discussion_marks(members)

    st.markdown("### 打点状态监测")
    col1, col2, col3 = st.columns(3)
    col1.metric("打点次数", len(st.session_state.discussion_marks))
    col2.metric("已参与成员", len(mark_result["active_members"]))
    col3.metric("风险值", mark_result["risk_score"])

    status = mark_result["status"]
    status_text = f"当前状态：{status}｜{mark_result['next_action']}"
    if status == "正常推进":
        st.success(status_text)
    elif status == "需要关注":
        st.warning(status_text)
    else:
        st.error(status_text)

    with st.expander("查看打点原因与事件统计"):
        for reason in mark_result["reasons"]:
            st.write(f"- {reason}")
        event_counter = mark_result["event_counter"]
        if event_counter:
            st.dataframe(
                pd.DataFrame(
                    [{"事件": event, "次数": count} for event, count in event_counter.items()]
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.info(mark_result["recommendation_reason"])
    if st.button("按打点生成助推提示", use_container_width=True):
        booster = generate_realtime_booster_with_llm(
            action_type=mark_result["recommended_action"],
            discussion_text=get_discussion_mark_text(),
            topic=settings["topic"],
            members=members,
            api_key=settings["api_key"],
            model=settings["deepseek_model"],
            base_url=settings["deepseek_base_url"],
        )
        booster["推荐原因"] = mark_result["recommendation_reason"]
        booster["来源模式"] = "课堂打点模式"
        st.session_state.realtime_booster_cards.insert(0, booster)
        st.rerun()


def render_discussion_marking_mode(settings: dict, members: list[str]) -> None:
    """
    渲染低负担课堂打点模式。
    """
    stage_plan = generate_stage_plan(settings["duration"])
    clamp_stage_index(len(stage_plan))
    current_stage = stage_plan[st.session_state.current_stage_index]["阶段"]

    st.markdown("### 课堂打点模式")
    st.caption("只记录状态信号，不要求逐字转写。适合课堂现场每 1-2 分钟快速记录一次。")

    event_options = ["观点", "反方", "证据", "问题", "总结", "跑题", "卡住"]
    col_speakers, col_events = st.columns(2)
    with col_speakers:
        mark_speakers = st.multiselect(
            "本轮参与成员",
            options=members,
            key="mark_speakers",
        )
    with col_events:
        mark_events = st.multiselect(
            "本轮事件",
            options=event_options,
            key="mark_events",
        )

    mark_note = st.text_input(
        "简短备注（可选，30字以内）",
        max_chars=30,
        placeholder="例如：围绕使用方式产生分歧",
        key="mark_note",
    )

    col_add, col_sync, col_clear = st.columns(3)
    with col_add:
        if st.button("添加课堂打点", type="primary", use_container_width=True):
            if not mark_speakers:
                st.warning("请至少选择一位参与成员。")
            elif not mark_events:
                st.warning("请至少选择一个事件。")
            else:
                st.session_state.discussion_marks.append(
                    {
                        "stage": current_stage,
                        "speakers": mark_speakers,
                        "events": mark_events,
                        "note": mark_note.strip(),
                    }
                )
                st.success("已添加课堂打点。")
                st.rerun()
    with col_sync:
        if st.button("同步打点文本", use_container_width=True):
            text = get_discussion_mark_text()
            if not text.strip():
                st.warning("还没有可同步的课堂打点。")
            else:
                st.session_state.discussion_text = text
                st.success("已将课堂打点同步到批量分析文本。")
    with col_clear:
        if st.button("清空课堂打点", use_container_width=True):
            st.session_state.discussion_marks = []
            st.success("已清空课堂打点。")
            st.rerun()

    if st.session_state.discussion_marks:
        st.markdown("#### 最近打点")
        for index, mark in list(enumerate(st.session_state.discussion_marks, start=1))[-5:]:
            speakers = "、".join(mark.get("speakers", []))
            events = "、".join(mark.get("events", []))
            note = mark.get("note", "")
            cols = st.columns([5, 1])
            cols[0].write(f"{index}. {mark.get('stage')}｜{speakers}｜{events}" + (f"｜{note}" if note else ""))
            if cols[1].button("删除", key=f"delete_mark_{index}", use_container_width=True):
                del st.session_state.discussion_marks[index - 1]
                st.rerun()


def render_realtime_booster_cards() -> None:
    """
    渲染实时助推提示卡，供精细记录和课堂打点模式共用。
    """
    st.markdown("### 实时助推提示卡")

    if not st.session_state.realtime_booster_cards:
        st.caption("暂无助推提示。点击上方按钮后生成。")
        return

    for index, card in enumerate(st.session_state.realtime_booster_cards[:5], start=1):
        source = card.get("来源", "local_rules")
        source_text = "DeepSeek" if source == "deepseek" else "本地规则"

        st.markdown(
            f"""
            <div style="padding: 16px; border-radius: 16px; border: 1px solid #DBEAFE; background-color: #EFF6FF; margin-bottom: 12px;">
                <h4 style="margin: 0 0 8px 0;">提示 {index}｜{card.get("类型", "助推提示")}</h4>
                <p style="font-size: 16px; margin: 0; color: #1F2937;">{card.get("提示", "")}</p>
                <p style="font-size: 13px; margin: 8px 0 0 0; color: #374151;">{card.get("推荐原因", "")}</p>
                <p style="font-size: 12px; margin: 8px 0 0 0; color: #6B7280;">来源：{source_text}｜{card.get("来源模式", "精细记录模式")}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if card.get("错误"):
            with st.expander("查看 API 回退错误"):
                st.code(card.get("错误"))


def init_teacher_groups(members: list[str]) -> None:
    """
    初始化教师看板的模拟小组数据。
    """
    if st.session_state.teacher_groups:
        return

    st.session_state.teacher_groups = {
        f"第{i}组": {
            "members": members,
            "stage_index": 0,
            "marks": [],
        }
        for i in range(1, 4)
    }


def load_teacher_demo_data(members: list[str]) -> None:
    """
    为教师看板载入一组课堂模拟数据。
    """
    st.session_state.teacher_groups = {
        "第1组": {
            "members": members,
            "stage_index": 2,
            "marks": [
                {"stage": "观点表达阶段", "speakers": ["A", "B"], "events": ["观点"], "note": "认为关键在使用方式"},
                {"stage": "分歧整理阶段", "speakers": ["C"], "events": ["反方"], "note": "担心直接复制答案"},
                {"stage": "证据补充阶段", "speakers": ["D"], "events": ["证据"], "note": "举了作业场景"},
            ],
        },
        "第2组": {
            "members": members,
            "stage_index": 2,
            "marks": [
                {"stage": "观点表达阶段", "speakers": ["A"], "events": ["观点"], "note": "AI会削弱思考"},
                {"stage": "分歧整理阶段", "speakers": ["B"], "events": ["观点"], "note": "同意A的看法"},
                {"stage": "证据补充阶段", "speakers": ["A", "B"], "events": ["观点"], "note": "尚未举例"},
            ],
        },
        "第3组": {
            "members": members,
            "stage_index": 1,
            "marks": [
                {"stage": "观点表达阶段", "speakers": ["A"], "events": ["观点"], "note": "开头后停住"},
                {"stage": "分歧整理阶段", "speakers": ["A"], "events": ["卡住"], "note": "其他成员未接话"},
            ],
        },
        "第4组": {
            "members": members,
            "stage_index": 3,
            "marks": [
                {"stage": "观点表达阶段", "speakers": ["A", "B"], "events": ["观点"], "note": "讨论学习软件"},
                {"stage": "分歧整理阶段", "speakers": ["C"], "events": ["跑题"], "note": "转到手机使用时间"},
                {"stage": "反方检验阶段", "speakers": ["D"], "events": ["问题"], "note": "需要拉回AI主题"},
            ],
        },
    }


def get_group_stage_name(group_data: dict, duration: int) -> str:
    """
    获取小组当前阶段名称。
    """
    stage_plan = generate_stage_plan(duration)
    if not stage_plan:
        return "未设置"
    stage_index = min(max(int(group_data.get("stage_index", 0)), 0), len(stage_plan) - 1)
    return stage_plan[stage_index]["阶段"]


def build_teacher_dashboard_rows(groups: dict, duration: int) -> list[dict]:
    """
    生成教师看板表格数据。
    """
    rows = []
    for group_name, group_data in groups.items():
        members = group_data.get("members", [])
        marks = group_data.get("marks", [])
        result = analyze_marks(marks, members)
        event_counter = result["event_counter"]
        issue_tags = []

        if result["silent_members"]:
            issue_tags.append("参与不足")
        if event_counter.get("证据", 0) == 0 and len(marks) >= 2:
            issue_tags.append("缺证据")
        if event_counter.get("反方", 0) == 0 and len(marks) >= 3:
            issue_tags.append("缺反方")
        if event_counter.get("总结", 0) == 0 and len(marks) >= 4:
            issue_tags.append("缺总结")
        if marks and "跑题" in marks[-1].get("events", []):
            issue_tags.append("跑题")
        if marks and "卡住" in marks[-1].get("events", []):
            issue_tags.append("卡住")

        rows.append(
            {
                "小组": group_name,
                "当前阶段": get_group_stage_name(group_data, duration),
                "打点次数": len(marks),
                "参与人数": f"{len(result['active_members'])}/{len(members)}",
                "风险状态": result["status"],
                "主要问题": "、".join(issue_tags) if issue_tags else "暂无",
                "推荐行动": result["recommendation_reason"],
                "风险值": result["risk_score"],
            }
        )

    status_rank = {"需要助推": 0, "需要关注": 1, "尚未打点": 2, "正常推进": 3}
    return sorted(rows, key=lambda row: (status_rank.get(row["风险状态"], 9), -row["风险值"]))


def render_teacher_dashboard(settings: dict) -> None:
    """
    Tab 7：教师看板模拟版。
    """
    st.subheader("七、教师看板（模拟版）")

    members = parse_members(settings["members_text"])
    stage_plan = generate_stage_plan(settings["duration"])
    event_options = ["观点", "反方", "证据", "问题", "总结", "跑题", "卡住"]

    init_teacher_groups(members)

    st.markdown("### 小组管理")
    col_name, col_add, col_demo, col_reset = st.columns([2, 1, 1, 1])
    with col_name:
        new_group_name = st.text_input("新增小组名称", value=f"第{len(st.session_state.teacher_groups) + 1}组")
    with col_add:
        st.write("")
        if st.button("添加小组", use_container_width=True):
            name = new_group_name.strip()
            if not name:
                st.warning("请输入小组名称。")
            elif name in st.session_state.teacher_groups:
                st.warning("该小组已存在。")
            else:
                st.session_state.teacher_groups[name] = {
                    "members": members,
                    "stage_index": 0,
                    "marks": [],
                }
                st.rerun()
    with col_demo:
        st.write("")
        if st.button("载入演示数据", use_container_width=True):
            load_teacher_demo_data(members)
            st.rerun()
    with col_reset:
        st.write("")
        if st.button("重置模拟数据", use_container_width=True):
            st.session_state.teacher_groups = {}
            init_teacher_groups(members)
            st.rerun()

    st.markdown("### 快速打点")
    group_names = list(st.session_state.teacher_groups.keys())
    selected_group = st.selectbox("选择小组", options=group_names, key="teacher_selected_group")
    group_data = st.session_state.teacher_groups[selected_group]
    group_members = group_data.get("members", members)

    col_stage, col_speakers, col_events = st.columns(3)
    with col_stage:
        selected_stage = st.selectbox(
            "当前阶段",
            options=list(range(len(stage_plan))),
            format_func=lambda i: stage_plan[i]["阶段"],
            index=min(max(group_data.get("stage_index", 0), 0), len(stage_plan) - 1),
            key=f"teacher_stage_{selected_group}",
        )
    with col_speakers:
        mark_speakers = st.multiselect(
            "参与成员",
            options=group_members,
            key=f"teacher_speakers_{selected_group}",
        )
    with col_events:
        mark_events = st.multiselect(
            "事件",
            options=event_options,
            key=f"teacher_events_{selected_group}",
        )

    note = st.text_input(
        "备注（可选，30字以内）",
        max_chars=30,
        key=f"teacher_note_{selected_group}",
    )

    col_mark, col_clear_group = st.columns(2)
    with col_mark:
        if st.button("给该组添加打点", type="primary", use_container_width=True):
            if not mark_speakers:
                st.warning("请至少选择一位参与成员。")
            elif not mark_events:
                st.warning("请至少选择一个事件。")
            else:
                group_data["stage_index"] = selected_stage
                group_data["marks"].append(
                    {
                        "stage": stage_plan[selected_stage]["阶段"],
                        "speakers": mark_speakers,
                        "events": mark_events,
                        "note": note.strip(),
                    }
                )
                st.rerun()
    with col_clear_group:
        if st.button("清空该组打点", use_container_width=True):
            group_data["marks"] = []
            st.rerun()

    st.markdown("### 全班小组状态")
    rows = build_teacher_dashboard_rows(st.session_state.teacher_groups, settings["duration"])
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("### 小组详情")
    detail_group = st.selectbox("查看小组详情", options=group_names, key="teacher_detail_group")
    detail_data = st.session_state.teacher_groups[detail_group]
    detail_result = analyze_marks(detail_data.get("marks", []), detail_data.get("members", members))

    col_status, col_active, col_risk = st.columns(3)
    col_status.metric("风险状态", detail_result["status"])
    col_active.metric("参与成员", f"{len(detail_result['active_members'])}/{len(detail_data.get('members', members))}")
    col_risk.metric("风险值", detail_result["risk_score"])

    st.info(detail_result["recommendation_reason"])
    with st.expander("查看原因与最近打点", expanded=True):
        for reason in detail_result["reasons"]:
            st.write(f"- {reason}")

        marks = detail_data.get("marks", [])
        if marks:
            recent_rows = [
                {
                    "轮次": index,
                    "阶段": mark.get("stage", ""),
                    "成员": "、".join(mark.get("speakers", [])),
                    "事件": "、".join(mark.get("events", [])),
                    "备注": mark.get("note", ""),
                }
                for index, mark in enumerate(marks[-8:], start=max(len(marks) - 7, 1))
            ]
            st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("该组暂无打点。")


def render_header() -> None:
    """
    顶部产品标题区。
    """
    st.markdown(
        """
        <div style="padding: 18px 22px; border-radius: 16px; background: linear-gradient(90deg, #EEF4FF, #F8FAFC); border: 1px solid #E5E7EB;">
            <h1 style="margin: 0; color: #1F2937;">思跃-实时小组讨论助推器智能体</h1>
            <p style="margin: 8px 0 0 0; color: #4B5563; font-size: 16px;">
            不是替学生完成讨论，而是在小组讨论过程中实时记录、监测卡住状态，并在需要时提供继续思考的方向。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")


def render_sidebar() -> dict:
    """
    渲染侧边栏任务设置区。
    """
    st.sidebar.title("任务设置")

    topic = st.sidebar.text_input(
        "讨论主题",
        value=st.session_state.topic,
        placeholder="请输入讨论主题",
    )

    members_text = st.sidebar.text_input(
        "小组成员",
        value=st.session_state.members_text,
        help="支持 A,B,C,D 或 A，B，C，D；为空则默认 A、B、C、D。",
    )

    duration = st.sidebar.number_input(
        "讨论时长（分钟）",
        min_value=5,
        max_value=120,
        value=int(st.session_state.duration),
        step=1,
    )

    output_requirement = st.sidebar.text_area(
        "最终产出要求",
        value=st.session_state.output_requirement,
        height=90,
    )

    st.sidebar.divider()

    st.sidebar.subheader("DeepSeek API 设置")

    api_key = st.sidebar.text_input(
        "DeepSeek API Key（可选）",
        value=st.session_state.api_key,
        type="password",
        help="不填写则使用本地规则分析；填写后优先调用 DeepSeek，失败会自动回退本地规则。",
    )

    model_options = [
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
    ]

    default_model = st.session_state.deepseek_model
    if default_model not in model_options:
        default_model = "deepseek-chat"

    deepseek_model = st.sidebar.selectbox(
        "DeepSeek 模型",
        options=model_options,
        index=model_options.index(default_model),
        help="建议先用 deepseek-chat；如果你的账号支持新模型，可尝试 deepseek-v4-flash。",
    )

    deepseek_base_url = st.sidebar.text_input(
        "Base URL",
        value=st.session_state.deepseek_base_url,
        help="默认使用 DeepSeek OpenAI 兼容接口地址。",
    )

    st.sidebar.caption(
        "说明：有 API Key 时会优先调用 DeepSeek；如果调用失败，系统会自动回退到本地规则分析。"
    )

    settings = {
        "topic": topic,
        "members_text": members_text,
        "duration": safe_int(duration, 15),
        "output_requirement": output_requirement,
        "api_key": api_key,
        "deepseek_model": deepseek_model,
        "deepseek_base_url": deepseek_base_url,
    }

    st.session_state.topic = topic
    st.session_state.members_text = members_text
    st.session_state.duration = safe_int(duration, 15)
    st.session_state.output_requirement = output_requirement
    st.session_state.api_key = api_key
    st.session_state.deepseek_model = deepseek_model
    st.session_state.deepseek_base_url = deepseek_base_url

    return settings


def render_task_creation(settings: dict) -> None:
    """
    Tab 1：任务创建区。
    """
    st.subheader("一、任务创建")

    members = parse_members(settings["members_text"])
    task_goal = generate_task_goal(settings["topic"], settings["output_requirement"])
    stage_plan = generate_stage_plan(settings["duration"])
    role_assignments = assign_roles(members)

    col1, col2, col3 = st.columns(3)
    col1.metric("讨论时长", f"{settings['duration']} 分钟")
    col2.metric("小组成员数", f"{len(members)} 人")
    col3.metric("讨论阶段", f"{len(stage_plan)} 个")

    st.write("")

    if st.button("创建讨论任务", type="primary", use_container_width=True):
        st.session_state.task_created = True
        st.success("讨论任务已创建。系统已生成讨论目标、阶段安排和角色分配。")

    if st.session_state.task_created:
        st.markdown("### 讨论目标")
        st.info(task_goal)

        st.markdown("### 建议讨论流程 / 阶段安排")
        st.dataframe(pd.DataFrame(stage_plan), use_container_width=True, hide_index=True)

        render_stage_progress(settings, key_prefix="task_stage")

        st.markdown("### 角色分配表")
        st.dataframe(pd.DataFrame(role_assignments), use_container_width=True, hide_index=True)

        st.markdown("### 课堂使用建议")
        st.markdown(
            """
            - 记录员在“实时讨论室”逐轮录入成员发言。
            - 系统会实时检测讨论是否出现停滞、附和、证据不足或参与不均衡。
            - 当讨论卡住时，点击对应的 AI 助推按钮，获得下一步思考方向。
            - 最终分析会生成“讨论过程时间轴”，标注关键观点与关键问题出现的具体轮次。
            - AI 不直接替小组完成答案，只提供继续讨论的线索。
            """
        )
    else:
        st.warning("请点击“创建讨论任务”生成讨论目标、阶段安排和角色分配。")


def render_realtime_discussion_room(settings: dict) -> None:
    """
    Tab 2：实时讨论室。
    """
    st.subheader("二、实时讨论室")

    members = parse_members(settings["members_text"])
    topic = settings["topic"]

    left, right = st.columns([1.15, 1])

    with left:
        render_discussion_marking_mode(settings, members)

        st.divider()

        st.markdown("### 单条发言录入")

        speaker = st.selectbox(
            "选择发言人",
            options=members,
            key="realtime_speaker_select",
        )

        realtime_input = st.text_area(
            "输入本轮发言",
            value=st.session_state.realtime_input,
            height=120,
            placeholder="例如：我觉得生成式AI可能会让学生减少独立思考，因为……",
        )

        col_add, col_clear = st.columns(2)

        with col_add:
            if st.button("添加到实时讨论记录", type="primary", use_container_width=True):
                content = realtime_input.strip()
                if not content:
                    st.warning("请输入本轮发言内容。")
                else:
                    st.session_state.realtime_discussion_lines.append(
                        {
                            "speaker": speaker,
                            "content": content,
                        }
                    )
                    st.session_state.realtime_input = ""
                    refresh_realtime_analysis(topic, members)
                    st.success("已添加发言，并完成实时状态更新。")
                    st.rerun()

        with col_clear:
            if st.button("清空当前实时讨论", use_container_width=True):
                st.session_state.realtime_discussion_lines = []
                st.session_state.discussion_marks = []
                st.session_state.realtime_booster_cards = []
                st.session_state.realtime_analysis_result = None
                st.session_state.discussion_text = ""
                st.success("已清空实时讨论记录。")
                st.rerun()

        st.markdown("### 当前讨论记录")

        if not st.session_state.realtime_discussion_lines:
            st.info("暂无实时讨论记录。请先添加第一条发言。")
        else:
            for idx, item in enumerate(st.session_state.realtime_discussion_lines, start=1):
                with st.expander(
                    f"第 {idx} 轮｜{item.get('speaker', '未知')}：{item.get('content', '')[:28]}",
                    expanded=False,
                ):
                    edit_speaker = st.selectbox(
                        "发言人",
                        options=members,
                        index=members.index(item.get("speaker")) if item.get("speaker") in members else 0,
                        key=f"edit_speaker_{idx}",
                    )
                    edit_content = st.text_area(
                        "发言内容",
                        value=item.get("content", ""),
                        height=90,
                        key=f"edit_content_{idx}",
                    )
                    col_save, col_delete = st.columns(2)
                    with col_save:
                        if st.button("保存修改", key=f"save_line_{idx}", use_container_width=True):
                            content = edit_content.strip()
                            if not content:
                                st.warning("发言内容不能为空。")
                            else:
                                st.session_state.realtime_discussion_lines[idx - 1] = {
                                    "speaker": edit_speaker,
                                    "content": content,
                                }
                                refresh_realtime_analysis(topic, members)
                                st.success("已保存修改。")
                                st.rerun()
                    with col_delete:
                        if st.button("删除本轮", key=f"delete_line_{idx}", use_container_width=True):
                            del st.session_state.realtime_discussion_lines[idx - 1]
                            refresh_realtime_analysis(topic, members)
                            st.success("已删除本轮发言。")
                            st.rerun()

        st.markdown("### 批量导入到实时讨论")

        with st.expander("从示例文本或粘贴文本导入"):
            if st.button("载入示例讨论文本到实时讨论室", use_container_width=True):
                sample_text = load_sample_text()
                if not sample_text:
                    st.error("未找到 sample_data/sample_discussion.txt 文件。")
                else:
                    from analyzer import parse_discussion_lines

                    parsed = parse_discussion_lines(sample_text)
                    st.session_state.realtime_discussion_lines = [
                        {"speaker": item["speaker"], "content": item["content"]}
                        for item in parsed
                    ]
                    refresh_realtime_analysis(topic, members)
                    st.success("已将示例文本导入实时讨论室。")
                    st.rerun()

            pasted_text = st.text_area(
                "也可以粘贴已有讨论文本，一次性导入",
                height=160,
                placeholder="A：我觉得……\nB：我同意……",
                key="realtime_bulk_import_text",
            )

            if st.button("导入粘贴文本", use_container_width=True):
                if not pasted_text.strip():
                    st.warning("请先粘贴讨论文本。")
                else:
                    from analyzer import parse_discussion_lines

                    parsed = parse_discussion_lines(pasted_text)
                    st.session_state.realtime_discussion_lines = [
                        {"speaker": item["speaker"], "content": item["content"]}
                        for item in parsed
                    ]
                    refresh_realtime_analysis(topic, members)
                    st.success("已导入讨论文本。")
                    st.rerun()

    with right:
        render_stage_progress(settings, compact=True, key_prefix="realtime_stage")

        render_marking_status(settings, members)

        st.markdown("### 实时讨论状态")

        discussion_text = get_realtime_discussion_text()

        if discussion_text.strip():
            result = analyze_locally(
                discussion_text=discussion_text,
                topic=topic,
                members=members,
            )
            st.session_state.realtime_analysis_result = result
        else:
            result = None

        if not result:
            st.info("添加发言后，这里会显示讨论状态、卡住风险和助推提示。")
            render_realtime_booster_cards()
            return

        participation_summary = result["participation_summary"]
        stuck_status = result["stuck_status"]
        score = result["score"]

        col1, col2, col3 = st.columns(3)
        col1.metric("发言轮次", participation_summary.get("total_count", 0))
        col2.metric("活跃成员", participation_summary.get("active_speakers", 0))
        col3.metric("实时得分", f"{score.get('total_score', 0)}/100")

        stuck_level = stuck_status.get("stuck_level", "未知")
        risk_score = stuck_status.get("risk_score", 0)

        if stuck_level == "正常推进":
            st.success(f"当前状态：{stuck_level}｜风险值：{risk_score}")
        elif stuck_level == "轻度卡住":
            st.warning(f"当前状态：{stuck_level}｜风险值：{risk_score}")
        elif stuck_level == "明显卡住":
            st.error(f"当前状态：{stuck_level}｜风险值：{risk_score}")
        else:
            st.info(f"当前状态：{stuck_level}｜风险值：{risk_score}")

        st.markdown("#### 状态原因")
        for reason in stuck_status.get("reasons", []):
            st.write(f"- {reason}")

        st.markdown("#### 下一步建议")
        st.info(stuck_status.get("next_action", "暂无建议。"))

        recommended_action, recommendation_reason = recommend_booster_action(result)
        st.markdown("#### 系统推荐助推")
        st.info(recommendation_reason)
        if st.button("生成推荐助推提示", use_container_width=True):
            booster = generate_realtime_booster_with_llm(
                action_type=recommended_action,
                discussion_text=get_realtime_discussion_text(),
                topic=settings["topic"],
                members=members,
                api_key=settings["api_key"],
                model=settings["deepseek_model"],
                base_url=settings["deepseek_base_url"],
            )
            booster["推荐原因"] = recommendation_reason
            st.session_state.realtime_booster_cards.insert(0, booster)
            st.rerun()

        st.markdown("### AI 助推按钮")

        col_a, col_b = st.columns(2)
        col_c, col_d = st.columns(2)
        col_e, col_f = st.columns(2)

        def add_booster_card(action_type: str) -> None:
            booster = generate_realtime_booster_with_llm(
                action_type=action_type,
                discussion_text=get_realtime_discussion_text(),
                topic=settings["topic"],
                members=members,
                api_key=settings["api_key"],
                model=settings["deepseek_model"],
                base_url=settings["deepseek_base_url"],
            )
            st.session_state.realtime_booster_cards.insert(0, booster)

        with col_a:
            if st.button("讨论卡住了", use_container_width=True):
                add_booster_card("stuck")
                st.rerun()

        with col_b:
            if st.button("需要反方观点", use_container_width=True):
                add_booster_card("opposition")
                st.rerun()

        with col_c:
            if st.button("需要证据案例", use_container_width=True):
                add_booster_card("evidence")
                st.rerun()

        with col_d:
            if st.button("帮我们总结", use_container_width=True):
                add_booster_card("summary")
                st.rerun()

        with col_e:
            if st.button("帮我们聚焦主题", use_container_width=True):
                add_booster_card("focus")
                st.rerun()

        with col_f:
            if st.button("同步到批量分析", use_container_width=True):
                sync_realtime_to_batch_text()
                st.success("已同步到批量文本分析区。")

        render_realtime_booster_cards()

        st.markdown("### 实时参与与贡献")
        participation_df = result["participation_df"]
        st.dataframe(participation_df, use_container_width=True, hide_index=True)


def render_batch_discussion_input(settings: dict) -> None:
    """
    Tab 3：批量文本分析。
    """
    st.subheader("三、批量文本分析")

    st.markdown(
        """
        这个模式适合讨论结束后，把完整讨论文本一次性粘贴进来做复盘分析。  
        如果你使用了“实时讨论室”，可以点击“同步到批量分析”自动带入文本。
        """
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        if st.button("载入示例讨论文本", use_container_width=True):
            sample_text = load_sample_text()
            if sample_text:
                st.session_state.discussion_text = sample_text
                st.success("已载入示例讨论文本。")
            else:
                st.error("未找到 sample_data/sample_discussion.txt 文件。")

    with col2:
        uploaded_file = st.file_uploader(
            "上传讨论文本文件（txt，可选）",
            type=["txt"],
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            raw = uploaded_file.read()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("gbk", errors="ignore")

            st.session_state.discussion_text = text
            st.success("已读取上传的讨论文本。")

    discussion_text = st.text_area(
        "请输入或粘贴小组讨论文本",
        value=st.session_state.discussion_text,
        height=360,
        placeholder="A：我觉得……\nB：我同意，因为……",
    )

    st.session_state.discussion_text = discussion_text

    st.markdown("### 讨论阶段提醒")
    stage_plan = generate_stage_plan(settings["duration"])
    st.dataframe(pd.DataFrame(stage_plan), use_container_width=True, hide_index=True)

    st.info("批量分析适合讨论后复盘；实时讨论室适合课堂现场逐轮记录和即时助推。")


def render_timeline(result: dict) -> None:
    """
    渲染讨论过程时间轴。
    """
    st.markdown("### 讨论过程时间轴")

    timeline = result.get("timeline", [])

    if not timeline:
        st.info("暂无时间轴事件。")
        return

    col_view1, col_view2 = st.columns([1, 1])

    with col_view1:
        event_filter = st.selectbox(
            "筛选事件类型",
            options=["全部", "观点提出", "问题出现"],
            key="timeline_event_filter",
        )

    with col_view2:
        label_options = ["全部"] + sorted(
            list(set([item.get("标签", "") for item in timeline if item.get("标签")]))
        )
        label_filter = st.selectbox(
            "筛选标签",
            options=label_options,
            key="timeline_label_filter",
        )

    filtered_timeline = timeline

    if event_filter != "全部":
        filtered_timeline = [
            item for item in filtered_timeline
            if item.get("事件类型") == event_filter
        ]

    if label_filter != "全部":
        filtered_timeline = [
            item for item in filtered_timeline
            if item.get("标签") == label_filter
        ]

    for event in filtered_timeline:
        event_type = event.get("事件类型", "")
        label = event.get("标签", "")
        round_no = event.get("轮次", "")
        speaker = event.get("成员", "未知")
        excerpt = event.get("发言摘录", "")
        explanation = event.get("说明", "")

        if event_type == "问题出现":
            border_color = "#FCA5A5"
            bg_color = "#FEF2F2"
            icon = "⚠️"
        else:
            border_color = "#93C5FD"
            bg_color = "#EFF6FF"
            icon = "💡"

        st.markdown(
            f"""
            <div style="padding: 14px 16px; border-radius: 14px; border: 1px solid {border_color}; background-color: {bg_color}; margin-bottom: 12px;">
                <div style="font-weight: 700; color: #111827;">
                    {icon} 第 {round_no} 轮之后｜{event_type}｜{label}
                </div>
                <div style="font-size: 14px; color: #374151; margin-top: 6px;">
                    <b>{speaker}：</b>{excerpt}
                </div>
                <div style="font-size: 14px; color: #4B5563; margin-top: 8px;">
                    {explanation}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("查看时间轴表格"):
        st.dataframe(pd.DataFrame(filtered_timeline), use_container_width=True, hide_index=True)


def render_process_analysis(settings: dict) -> None:
    """
    Tab 4：过程分析区。
    """
    st.subheader("四、过程分析")

    members = parse_members(settings["members_text"])

    if not st.session_state.discussion_text.strip():
        st.warning("讨论文本为空。请先在“实时讨论室”添加发言，或在“批量文本分析”中输入文本。")
        return

    col_a, col_b = st.columns([2, 1])

    with col_a:
        analyze_clicked = st.button(
            "开始分析讨论过程",
            type="primary",
            use_container_width=True,
        )

    with col_b:
        if settings.get("api_key"):
            st.caption(f"当前模式：DeepSeek API｜{settings.get('deepseek_model')}")
        else:
            st.caption("当前模式：本地规则分析")

    if analyze_clicked:
        with st.spinner("正在分析讨论过程，请稍候……"):
            st.session_state.analysis_result = analyze_with_llm(
                discussion_text=st.session_state.discussion_text,
                topic=settings["topic"],
                api_key=settings["api_key"],
                members=members,
                model=settings["deepseek_model"],
                base_url=settings["deepseek_base_url"],
            )

        st.success("讨论过程分析完成。")

    if not st.session_state.analysis_result:
        st.info("点击“开始分析讨论过程”后，将生成参与度统计、时间轴、观点墙、问题诊断和质量评分。")
        return

    result = st.session_state.analysis_result

    analysis_source = result.get("analysis_source", "local_rules")
    llm_error = result.get("llm_error", "")

    if analysis_source == "deepseek":
        st.success("当前分析来源：DeepSeek API")
    elif analysis_source == "local_rules_fallback":
        st.warning("DeepSeek 调用失败，已自动回退到本地规则分析。")
        with st.expander("查看 DeepSeek 错误信息"):
            st.code(llm_error)
    else:
        st.info("当前分析来源：本地规则分析")

    participation_df = result["participation_df"]
    participation_summary = result["participation_summary"]
    diagnostics = result["diagnostics"]
    score = result["score"]
    stuck_status = result.get("stuck_status", {})

    existing_problem_count = len([d for d in diagnostics if d.get("是否存在")])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("讨论总分", f"{score.get('total_score', 0)}/100")
    col2.metric("实际发言人数", f"{participation_summary.get('active_speakers', 0)}")
    col3.metric("诊断问题数", f"{existing_problem_count}")
    col4.metric("卡住状态", stuck_status.get("stuck_level", "未知"))

    st.markdown("### 实时卡住状态")
    if stuck_status:
        if stuck_status.get("stuck_level") == "正常推进":
            st.success(stuck_status.get("next_action", "当前讨论推进正常。"))
        elif stuck_status.get("stuck_level") == "轻度卡住":
            st.warning(stuck_status.get("next_action", "讨论存在轻度卡住。"))
        else:
            st.error(stuck_status.get("next_action", "讨论存在明显卡住。"))

        with st.expander("查看卡住原因"):
            for reason in stuck_status.get("reasons", []):
                st.write(f"- {reason}")

    st.markdown("### 参与与贡献统计表")
    st.dataframe(participation_df, use_container_width=True, hide_index=True)

    st.markdown("### 发言次数柱状图")

    chart_df = participation_df[["成员", "发言次数"]].copy()
    fig = px.bar(
        chart_df,
        x="成员",
        y="发言次数",
        text="发言次数",
        title="成员发言次数统计",
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    if "贡献分" in participation_df.columns:
        st.markdown("### 综合贡献分柱状图")
        contribution_df = participation_df[["成员", "贡献分", "贡献等级"]].copy()
        contribution_fig = px.bar(
            contribution_df,
            x="成员",
            y="贡献分",
            color="贡献等级",
            text="贡献分",
            title="成员综合贡献分统计",
        )
        contribution_fig.update_layout(height=420)
        st.plotly_chart(contribution_fig, use_container_width=True)

    st.markdown("### 系统参与建议")
    for suggestion in result["participation_suggestions"]:
        st.info(suggestion)

    render_timeline(result)

    st.markdown("### 观点墙")
    viewpoint_wall = result["viewpoint_wall"]

    categories = ["支持观点", "反对观点", "证据材料", "疑问问题", "待确认内容"]
    cols = st.columns(5)

    for index, category in enumerate(categories):
        with cols[index]:
            st.markdown(f"#### {category}")
            records = viewpoint_wall.get(category, [])
            if not records:
                st.caption("暂无")
            else:
                for item in records:
                    st.markdown(
                        f"""
                        <div style="padding: 10px; border-radius: 12px; border: 1px solid #E5E7EB; margin-bottom: 8px; background-color: #FFFFFF;">
                            <b>{item.get("成员", "未知")}</b><br/>
                            <span style="font-size: 14px;">{item.get("内容", "")}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown("### 问题诊断卡")
    for item in diagnostics:
        status = "存在" if item.get("是否存在") else "未明显发现"

        if item.get("是否存在"):
            st.error(f"**{item.get('问题')}：{status}**")
        else:
            st.success(f"**{item.get('问题')}：{status}**")

        with st.expander(f"查看说明：{item.get('问题')}"):
            st.write(item.get("说明"))

    st.markdown("### 讨论质量评分")
    score_df = pd.DataFrame(score.get("items", []))
    st.dataframe(score_df, use_container_width=True, hide_index=True)

    st.markdown("### 教师点评摘要")
    teacher_review = generate_teacher_review(
        score=score,
        diagnostics=diagnostics,
        participation_summary=participation_summary,
        viewpoint_wall=viewpoint_wall,
    )
    col_highlight, col_concern, col_question = st.columns(3)
    with col_highlight:
        st.markdown("#### 亮点")
        for item in teacher_review["亮点"]:
            st.success(item)
    with col_concern:
        st.markdown("#### 需要关注")
        for item in teacher_review["需要关注"]:
            st.warning(item)
    with col_question:
        st.markdown("#### 教师追问")
        for item in teacher_review["教师追问"]:
            st.info(item)


def render_booster_prompts() -> None:
    """
    Tab 5：助推提示区。
    """
    st.subheader("五、助推提示")

    if not st.session_state.analysis_result and not st.session_state.realtime_booster_cards:
        st.warning("请先在“实时讨论室”生成助推提示，或在“过程分析”页面完成讨论分析。")
        return

    if st.session_state.realtime_booster_cards:
        st.markdown("### 实时助推提示卡")
        for index, item in enumerate(st.session_state.realtime_booster_cards, start=1):
            st.markdown(
                f"""
                <div style="padding: 18px; border-radius: 16px; border: 1px solid #DBEAFE; background-color: #EFF6FF; margin-bottom: 14px;">
                    <h4 style="margin: 0 0 8px 0;">实时提示 {index}｜{item.get("类型", "助推提示")}</h4>
                    <p style="font-size: 16px; margin: 0; color: #1F2937;">{item.get("提示", "")}</p>
                    <p style="font-size: 13px; margin: 8px 0 0 0; color: #374151;">{item.get("推荐原因", "")}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.analysis_result:
        st.markdown("### 系统综合助推提示")
        booster_prompts = st.session_state.analysis_result["booster_prompts"]

        for index, item in enumerate(booster_prompts, start=1):
            st.markdown(
                f"""
                <div style="padding: 18px; border-radius: 16px; border: 1px solid #E5E7EB; background-color: #F9FAFB; margin-bottom: 14px;">
                    <h4 style="margin: 0 0 8px 0;">综合提示 {index}｜{item.get("类型")}</h4>
                    <p style="font-size: 16px; margin: 0; color: #1F2937;">{item.get("提示")}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### 课堂使用方式")
    st.markdown(
        """
        - 实时提示卡用于讨论进行中，帮助小组继续说下去。
        - 综合提示卡用于阶段复盘，帮助小组修正讨论结构。
        - AI 不直接替小组给最终答案，而是提供聚焦、证据、反方、总结等推进线索。
        """
    )


def render_report_export(settings: dict) -> None:
    """
    Tab 6：报告导出区。
    """
    st.subheader("六、报告导出")

    if not st.session_state.analysis_result:
        st.warning("请先在“过程分析”页面完成讨论分析。")
        return

    members = parse_members(settings["members_text"])
    role_assignments = assign_roles(members)
    stage_plan = generate_stage_plan(settings["duration"])
    task_goal = generate_task_goal(settings["topic"], settings["output_requirement"])

    result = st.session_state.analysis_result
    teacher_review = generate_teacher_review(
        score=result["score"],
        diagnostics=result["diagnostics"],
        participation_summary=result["participation_summary"],
        viewpoint_wall=result["viewpoint_wall"],
    )

    if st.button("生成讨论报告", type="primary", use_container_width=True):
        st.session_state.markdown_report = generate_markdown_report(
            topic=settings["topic"],
            task_goal=task_goal,
            output_requirement=settings["output_requirement"],
            role_assignments=role_assignments,
            stage_plan=stage_plan,
            participation_df=result["participation_df"],
            participation_summary=result["participation_summary"],
            participation_suggestions=result["participation_suggestions"],
            viewpoint_wall=result["viewpoint_wall"],
            diagnostics=result["diagnostics"],
            booster_prompts=result["booster_prompts"],
            score=result["score"],
            timeline=result.get("timeline", []),
        )
        st.success("讨论报告已生成。")

    if st.session_state.markdown_report:
        st.markdown("### 报告预览")
        st.markdown(st.session_state.markdown_report)

        export_payload = {
            "topic": settings["topic"],
            "members": members,
            "duration": settings["duration"],
            "output_requirement": settings["output_requirement"],
            "task_goal": task_goal,
            "role_assignments": role_assignments,
            "stage_plan": stage_plan,
            "discussion_text": st.session_state.discussion_text,
            "realtime_discussion_lines": st.session_state.realtime_discussion_lines,
            "discussion_marks": st.session_state.discussion_marks,
            "realtime_booster_cards": st.session_state.realtime_booster_cards,
            "analysis_source": result.get("analysis_source", "local_rules"),
            "llm_error": result.get("llm_error", ""),
            "analysis": {
                "parsed_lines": result["parsed_lines"],
                "participation_summary": result["participation_summary"],
                "participation_suggestions": result["participation_suggestions"],
                "viewpoint_wall": result["viewpoint_wall"],
                "diagnostics": result["diagnostics"],
                "booster_prompts": result["booster_prompts"],
                "stuck_status": result.get("stuck_status", {}),
                "timeline": result.get("timeline", []),
                "score": result["score"],
                "teacher_review": teacher_review,
            },
        }

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label="下载 Markdown 报告",
                data=st.session_state.markdown_report,
                file_name="DiscussPilot_小组讨论报告.md",
                mime="text/markdown",
                use_container_width=True,
            )

        with col2:
            st.download_button(
                label="下载 JSON 数据",
                data=to_json_download(export_payload),
                file_name="DiscussPilot_讨论数据.json",
                mime="application/json",
                use_container_width=True,
            )
    else:
        st.info("点击“生成讨论报告”后，可预览并下载 Markdown 报告与 JSON 数据。")


def main() -> None:
    """
    Streamlit 主入口。
    """
    init_session_state()
    render_header()

    settings = render_sidebar()

    tabs = st.tabs(
        [
            "1. 任务创建",
            "2. 实时讨论室",
            "3. 批量文本分析",
            "4. 过程分析",
            "5. 助推提示",
            "6. 报告导出",
            "7. 教师看板",
        ]
    )

    with tabs[0]:
        render_task_creation(settings)

    with tabs[1]:
        render_realtime_discussion_room(settings)

    with tabs[2]:
        render_batch_discussion_input(settings)

    with tabs[3]:
        render_process_analysis(settings)

    with tabs[4]:
        render_booster_prompts()

    with tabs[5]:
        render_report_export(settings)

    with tabs[6]:
        render_teacher_dashboard(settings)


if __name__ == "__main__":
    main()
