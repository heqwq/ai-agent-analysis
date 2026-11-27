"""配置模块：集中管理运行参数与路径。

设计要点：
1. 所有"动作"（读环境变量、创建目录）都包在函数里，import 本模块不产生副作用。
2. 路径基于 __file__ 定位，与启动时的工作目录无关。
3. API Key 只从环境变量读取，绝不写入代码。
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录：本文件所在位置。无论从哪里启动都能正确定位。
BASE_DIR = Path(__file__).resolve().parent

# 运行时产物目录（已在 .gitignore 中排除，不进版本库）
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
PLOT_DIR = BASE_DIR / "outputs" / "plots"
SAMPLE_CSV = BASE_DIR / "data" / "sample_orders.csv"


def load_settings() -> dict:
    """读取 .env 并返回运行配置。

    这是"动作"，必须显式调用，不写在模块顶层——
    否则任何 import 本模块的代码都会连带触发环境变量读取。
    """
    load_dotenv(BASE_DIR / ".env")
    return {
        "api_key": os.getenv("DEEPSEEK_API_KEY", "").strip(),
        "base_url": os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com").strip(),
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        "temperature": float(os.getenv("DEEPSEEK_TEMPERATURE", "0")),
        "request_timeout": float(os.getenv("DEEPSEEK_TIMEOUT", "60")),
        "max_retries": int(os.getenv("DEEPSEEK_MAX_RETRIES", "2")),
    }


def require_api_key(settings: dict) -> str:
    """校验 API Key 存在，缺失时给出可操作的报错信息。

    提前失败（fail fast）：在组装 Agent 时就报错，
    而不是等真正调用 API 才抛出一个难以理解的 401。
    """
    key = settings.get("api_key", "")
    if not key:
        raise RuntimeError(
            "未检测到 DEEPSEEK_API_KEY。请复制 .env.example 为 .env 并填入你的密钥：\n"
            "  DEEPSEEK_API_KEY=sk-你的密钥"
        )
    return key
