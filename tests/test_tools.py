"""工具层单元测试：验证 3σ 判定与错误处理是否符合预期。

运行方式（项目根目录）：
    python -m pytest tests/ -v
或不装 pytest 直接跑：
    python tests/test_tools.py

这些测试不需要 API Key，全部是本地纯计算。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import compute_bounds, detect_anomaly, get_data_info  # noqa: E402


@pytest.fixture
def csv_file(tmp_path):
    """构造一份可预测的数据：均值 100，含一个极端异常值 1000。"""
    df = pd.DataFrame({"value": [100.0] * 20 + [1000.0]})
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_compute_bounds_normal():
    """正常数据应算出合理的上下界，且上界大于下界。"""
    mean, std, lower, upper = compute_bounds(pd.Series([10.0, 12.0, 11.0, 13.0]))
    assert lower < mean < upper
    assert std > 0


def test_compute_bounds_rejects_zero_variance():
    """全部相同的数据标准差为 0，应明确报错而不是返回无意义的区间。"""
    with pytest.raises(ValueError, match="无波动"):
        compute_bounds(pd.Series([5.0, 5.0, 5.0]))


def test_compute_bounds_rejects_too_few_rows():
    """有效数值不足 2 条时应报错。"""
    with pytest.raises(ValueError, match="不足"):
        compute_bounds(pd.Series([1.0]))


def test_detect_anomaly_finds_outlier(csv_file):
    """极端值 1000 应被识别为异常。"""
    result = detect_anomaly.invoke({"csv_path": csv_file, "column_name": "value"})
    assert "异常：1 条" in result


def test_detect_anomaly_counts_duplicates(tmp_path):
    """完全重复行应被准确计数。"""
    df = pd.DataFrame({"value": [10.0, 12.0, 11.0, 13.0, 10.0, 12.0]})
    path = tmp_path / "dup.csv"
    df.to_csv(path, index=False)
    result = detect_anomaly.invoke({"csv_path": str(path), "column_name": "value"})
    assert "2 条完全重复行" in result


def test_detect_anomaly_unknown_column(csv_file):
    """列名不存在时应返回可读提示并列出可用列名，而不是抛异常。"""
    result = detect_anomaly.invoke({"csv_path": csv_file, "column_name": "不存在的列"})
    assert "不存在" in result
    assert "value" in result


def test_detect_anomaly_non_numeric_column(tmp_path):
    """非数值列应被拒绝，并提示改选数值列。"""
    df = pd.DataFrame({"text": ["a", "b", "c"], "value": [1.0, 2.0, 3.0]})
    path = tmp_path / "mixed.csv"
    df.to_csv(path, index=False)
    result = detect_anomaly.invoke({"csv_path": str(path), "column_name": "text"})
    assert "不是数值类型" in result


def test_get_data_info_missing_file():
    """文件不存在时返回友好提示，不抛异常——这是 Agent 能读懂并纠正的反馈。"""
    result = get_data_info.invoke({"csv_path": "肯定不存在的文件.csv"})
    assert "文件不存在" in result


def test_get_data_info_marks_numeric(csv_file):
    """应标注哪些列是可分析的数值列。"""
    result = get_data_info.invoke({"csv_path": csv_file})
    assert "数值列（可分析）" in result


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
