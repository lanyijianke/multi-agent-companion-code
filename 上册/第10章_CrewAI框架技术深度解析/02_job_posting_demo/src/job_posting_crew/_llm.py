"""构建 CrewAI LLM 客户端的共享辅助模块。

优先从项目根目录 model_configs.json 读取（默认 volc_engine），
回退到 OPENAI_API_KEY 等环境变量。
"""
import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from crewai import LLM


def build_llm(temperature: float = 0.3):
    config_path = None
    for parent in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        candidate = parent / "model_configs.json"
        if candidate.exists():
            config_path = candidate
            break

    provider = os.getenv("MODEL_PROVIDER", "volc_engine")

    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8")).get(provider, {})
        if cfg.get("api_key"):
            return LLM(
                model=f"openai/{cfg['model']}",
                base_url=cfg.get("base_url"),
                api_key=cfg["api_key"],
                temperature=temperature,
            )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("错误：未找到模型配置。请在项目根目录配置 model_configs.json，或设置环境变量 OPENAI_API_KEY。")
        sys.exit(1)

    model_name = os.getenv("OPENAI_MODEL", "gpt-4")
    kwargs = {"model": model_name, "api_key": api_key, "temperature": temperature}
    if os.getenv("OPENAI_BASE_URL"):
        kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
    return LLM(**kwargs)
