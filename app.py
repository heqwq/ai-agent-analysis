"""前端视图层（Streamlit 入口）。

设计要点：
1. 入口文件不加 __main__ 守卫——streamlit run 的机制就是从头执行整个脚本。
2. Agent 在点击按钮时才组装（调用 build_agent），import 阶段不建立模型连接。
3. 上传文件与图表都写入固定目录，用 Path 定位，不依赖启动时的工作目录。
"""
from __future__ import annotations

import streamlit as st

from agent import build_agent
from config import PLOT_DIR, SAMPLE_CSV, UPLOAD_DIR

st.set_page_config(page_title="智能数据异常检测", page_icon="🛡️", layout="wide")
st.title("🛡️ 智能数据异常检测系统")
st.caption("上传 CSV → AI 自动调度算法查重、用 3σ 原则找异常 → 输出诊断报告与图表")

with st.sidebar:
    st.header("说明")
    st.markdown(
        "- **大模型只做调度**，不碰原始数据\n"
        "- **计算全在本地**（Pandas + 3σ）\n"
        "- 仅把统计结论传给模型，降低数据泄露风险"
    )
    st.divider()
    st.caption("3σ 原则假设数据近似正态分布，长尾数据请结合业务阈值复核。")

uploaded_file = st.file_uploader("上传 CSV 文件（需包含数值列）", type="csv")

use_sample = st.checkbox("没有数据？使用内置样例（含 5 条重复 + 3 个异常）")

data_path = None
if uploaded_file is not None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    data_path = UPLOAD_DIR / "uploaded.csv"
    data_path.write_bytes(uploaded_file.getbuffer())
    st.success(f"已接收：{uploaded_file.name}")
elif use_sample:
    if SAMPLE_CSV.exists():
        data_path = SAMPLE_CSV
        st.info(f"使用内置样例：{SAMPLE_CSV.name}")
    else:
        st.warning("样例数据缺失，请上传自己的 CSV。")

if data_path is not None:
    user_input = st.text_input(
        "分析要求",
        value="帮我检测这份数据有没有重复行或异常值，并画个图。",
    )

    if st.button("开始分析", type="primary"):
        with st.spinner("AI 正在调度工具分析，请稍候…"):
            try:
                agent = build_agent()
                response = agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": f"文件路径是 '{data_path}'。任务：{user_input}",
                            }
                        ]
                    }
                )

                st.markdown("### 🤖 AI 诊断报告")
                st.info(response["messages"][-1].content)

                plots = sorted(
                    PLOT_DIR.glob("plot_*.png"),
                    key=lambda p: p.stat().st_mtime,
                )
                if plots:
                    st.markdown("### 📊 可视化图表")
                    st.image(str(plots[-1]), use_container_width=True)
                else:
                    st.caption("本次未生成图表（可能所选列不适合绘图）。")

            except Exception as exc:
                st.error(f"运行出错：{exc}")
                st.caption("常见原因：未配置 .env 中的 DEEPSEEK_API_KEY、网络不通、或所选列不是数值列。")
