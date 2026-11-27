"""工具执行层：Agent 可调用的三个能力。

设计要点：
1. 每个工具都是"门口"——接收外部传入的路径与列名，必须用 try/except 兜住失败，
   把错误转成 Agent 能读懂的文本反馈，而不是让异常冒泡终止整个应用。
2. 计算逻辑（3σ 判定）抽成独立纯函数，便于单独测试与复用。
3. 所有产物写入固定目录，不污染工作目录。
"""
from __future__ import annotations

import uuid
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 无界面后端，避免服务端环境缺少 GUI 时报错
import matplotlib.pyplot as plt
import pandas as pd
from langchain.tools import tool

from config import PLOT_DIR

# 中文字体与负号显示（配置项，非动作，可放模块顶层）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SIGMA = 3.0  # 3σ 原则（拉依达准则）


def compute_bounds(series: pd.Series) -> tuple[float, float, float, float]:
    """计算均值、标准差与 3σ 上下界。

    纯计算函数，不做 IO，出错直接抛出由调用方处理。
    返回 (mean, std, lower, upper)。
    """
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if len(numeric) < 2:
        raise ValueError("有效数值不足 2 条，无法计算标准差。")
    mean = float(numeric.mean())
    std = float(numeric.std())
    if std == 0 or pd.isna(std):
        raise ValueError("数据无波动（标准差为 0），3σ 原则不适用。")
    return mean, std, mean - SIGMA * std, mean + SIGMA * std


@tool
def get_data_info(csv_path: str) -> str:
    """读取 CSV 文件，返回行数、列名与数据类型。分析前必须先调用此工具了解数据结构。

    参数:
        csv_path: CSV 文件的路径
    """
    try:
        path = Path(csv_path)
        if not path.exists():
            return f"读取失败：文件不存在（{csv_path}）。请确认路径是否正确。"

        df = pd.read_csv(path)
        lines = [f"文件读取成功：共 {len(df)} 行、{len(df.columns)} 列。各列信息："]
        for col in df.columns:
            dtype = df[col].dtype
            kind = "数值列（可分析）" if pd.api.types.is_numeric_dtype(df[col]) else "非数值列"
            nulls = int(df[col].isna().sum())
            lines.append(f"- {col} | 类型 {dtype} | {kind} | 空值 {nulls} 个")
        return "\n".join(lines)
    except Exception as exc:
        return f"读取失败：{exc}"


@tool
def detect_anomaly(csv_path: str, column_name: str) -> str:
    """检测数据质量：统计完全重复行，并用 3σ 原则找出指定数值列的异常值。

    参数:
        csv_path: CSV 文件的路径
        column_name: 要分析的数值列名（须先用 get_data_info 确认）
    """
    try:
        df = pd.read_csv(csv_path)

        if column_name not in df.columns:
            available = ", ".join(map(str, df.columns))
            return f"列名 '{column_name}' 不存在。可用列名：{available}"

        if not pd.api.types.is_numeric_dtype(df[column_name]):
            return f"列 '{column_name}' 不是数值类型，无法用 3σ 原则检测。请改选数值列。"

        duplicate_count = int(df.duplicated().sum())
        mean, std, lower, upper = compute_bounds(df[column_name])

        numeric = pd.to_numeric(df[column_name], errors="coerce")
        mask = (numeric > upper) | (numeric < lower)
        outliers = df[mask.fillna(False)]

        report = [
            "【数据质量诊断报告】",
            f"1. 查重：发现 {duplicate_count} 条完全重复行"
            + ("（建议去重后再分析）。" if duplicate_count else "（数据无重复）。"),
            f"2. 统计：列 '{column_name}' 均值 {mean:.2f}，标准差 {std:.2f}。",
            f"3. 正常区间（均值 ±{SIGMA:.0f}σ）：[{lower:.2f}, {upper:.2f}]。",
            f"4. 异常：{len(outliers)} 条超出正常区间"
            + (f"，占有效数据的 {len(outliers) / len(df) * 100:.2f}%。" if len(df) else "。"),
        ]

        if len(outliers):
            preview = [
                f"第 {idx} 行 = {numeric.loc[idx]:.2f}"
                for idx in outliers.index[:10]
            ]
            report.append("   异常明细（最多展示 10 条）：" + "; ".join(preview))
            report.append(
                "   说明：3σ 原则假设数据近似正态分布。若数据本身长尾或含季节性，"
                "建议结合业务阈值复核，避免把正常极值误判为异常。"
            )
        else:
            report.append("   结论：未发现超出 3σ 范围的异常值。")

        return "\n".join(report)
    except Exception as exc:
        return f"检测失败：{exc}"


@tool
def plot_anomalies(csv_path: str, column_name: str) -> str:
    """生成折线图并用红点标注 3σ 异常值，同时画出正常区间参考线。

    参数:
        csv_path: CSV 文件的路径
        column_name: 要绘制的数值列名
    """
    try:
        df = pd.read_csv(csv_path)
        if column_name not in df.columns:
            return f"绘图失败：列名 '{column_name}' 不存在。"

        mean, std, lower, upper = compute_bounds(df[column_name])
        numeric = pd.to_numeric(df[column_name], errors="coerce")
        mask = ((numeric > upper) | (numeric < lower)).fillna(False)

        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(df.index, numeric, color="#1f77b4", linewidth=1.2, label="数据序列")
        ax.scatter(df.index[mask], numeric[mask], color="#d62728", s=45,
                   zorder=3, label=f"异常点（{int(mask.sum())} 个）")
        ax.axhline(upper, color="#ff7f0e", linestyle="--", linewidth=1, label="3σ 上界")
        ax.axhline(lower, color="#ff7f0e", linestyle="--", linewidth=1, label="3σ 下界")
        ax.axhline(mean, color="#2ca02c", linestyle=":", linewidth=1, label="均值")

        ax.set_title(f"{column_name} 异常检测（3σ 原则）")
        ax.set_xlabel("行号")
        ax.set_ylabel(column_name)
        ax.legend(loc="best", fontsize=9)
        ax.grid(alpha=0.25)
        fig.tight_layout()

        # 创建目录是"动作"，放在函数内而非模块顶层
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        filename = f"plot_{uuid.uuid4().hex[:8]}.png"
        fig.savefig(PLOT_DIR / filename, dpi=120)
        plt.close(fig)

        return f"绘图成功：{filename}（已标注 {int(mask.sum())} 个异常点与 3σ 参考线）"
    except Exception as exc:
        plt.close("all")
        return f"绘图失败：{exc}"


if __name__ == "__main__":
    # 独立自测：不需要 API Key，纯本地计算
    from config import SAMPLE_CSV

    print("[tools 自测] 使用样例数据:", SAMPLE_CSV)
    print(get_data_info.invoke({"csv_path": str(SAMPLE_CSV)}))
    print()
    print(detect_anomaly.invoke({"csv_path": str(SAMPLE_CSV), "column_name": "amount"}))
    print()
    print(plot_anomalies.invoke({"csv_path": str(SAMPLE_CSV), "column_name": "amount"}))
