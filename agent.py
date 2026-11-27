"""Agent 调度层：把大模型与工具组装成可执行的分析智能体。

设计要点：
1. 定义（SYSTEM_PROMPT、build_agent）在模块顶层；动作（读配置、建连接）在函数内。
   因此 `import agent` 不会触发任何网络请求或环境变量读取。
2. 末尾的 __main__ 守卫提供独立自测入口，被导入时整段跳过。
"""
from __future__ import annotations

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from config import load_settings, require_api_key
from tools import detect_anomaly, get_data_info, plot_anomalies

SYSTEM_PROMPT = """你是一个严谨的数据分析师，负责结构化数据的异常检测。

工作流程（必须按顺序执行）：
1. 收到文件路径后，先调用 get_data_info 查看列名与数据类型。
2. 根据用户要求选择一个数值列；用户未指定时，选择最具业务意义的金额或数量列。
3. 调用 detect_anomaly 执行查重与 3σ 异常检测。
4. 调用 plot_anomalies 生成标注异常点的图表。
5. 用中文汇报诊断报告。

汇报要求：
- 先给结论，再给依据，最后给建议。
- 所有数字必须来自工具返回结果，禁止自行推算或估计。
- 工具返回错误时，如实说明失败原因，不要编造分析结果。
- 若数据显示无异常，明确说明"未发现异常"，不要为了凑结论而夸大。"""


def build_agent():
    """组装并返回 Agent 实例。

    这是"动作"：读取配置、建立模型连接、挂载工具。
    包在函数里，所以 import 本模块时不会执行。
    """
    settings = load_settings()
    api_key = require_api_key(settings)

    llm = ChatOpenAI(
        model=settings["model"],
        api_key=api_key,
        base_url=settings["base_url"],
        temperature=settings["temperature"],
        timeout=settings["request_timeout"],
        max_retries=settings["max_retries"],
    )

    return create_agent(
        model=llm,
        tools=[get_data_info, detect_anomaly, plot_anomalies],
        system_prompt=SYSTEM_PROMPT,
    )


if __name__ == "__main__":
    # 独立自测：直接运行本文件时才会执行，被 import 时整段跳过。
    from config import SAMPLE_CSV

    print(f"[自测] __name__ = {__name__}")
    print(f"[自测] 样例数据: {SAMPLE_CSV}")

    agent = build_agent()
    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"文件路径是 '{SAMPLE_CSV}'。"
                        "请检测数据中的重复行与异常值，并生成图表。"
                    ),
                }
            ]
        }
    )
    print("\n[诊断报告]\n" + result["messages"][-1].content)
