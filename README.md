# DiscussPilot：小组讨论助推器智能体

DiscussPilot 是一个面向课堂小组讨论的本地 Streamlit Web 应用。它不是普通聊天机器人，而是一个用于分析和助推小组讨论过程的课程作业项目。

## 一、项目功能

本项目支持：

1. 创建讨论任务
2. 输入讨论主题、小组成员、讨论时长和最终产出要求
3. 自动生成讨论目标、建议流程和阶段安排
4. 自动分配小组角色
5. 支持输入、粘贴或上传讨论文本
6. 支持载入示例讨论文本
7. 解析 A：、B：、C：等发言格式
8. 统计成员发言次数、发言字数和发言占比
9. 可视化成员参与度
10. 自动生成观点墙
11. 诊断讨论问题
12. 生成智能助推提示卡
13. 生成讨论质量评分
14. 生成 Markdown 讨论报告
15. 下载 Markdown 报告和 JSON 数据

## 二、技术栈

- Python 3.10+
- Streamlit
- pandas
- plotly
- JSON / session_state 本地状态管理

本项目默认使用本地规则分析，不需要 API Key 即可运行。

## 三、项目结构

```text
discussion_agent/
│
├── app.py
├── requirements.txt
├── README.md
├── prompts.py
├── analyzer.py
├── report_generator.py
├── utils.py
└── sample_data/
    └── sample_discussion.txt