#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Promptfoo 运行器 - 从 model_configs.json 读取 API Key 后调用 Promptfoo

解决两个问题：
1. promptfoo 的 openai:chat: 类型 provider 只接受 OPENAI_API_KEY 环境变量
   （apiKeyEnvar 字段存在已知 bug），而本项目使用 model_configs.json 统一管理 API Key。
2. llm-rubric 的评分模型不会继承 providers 中的 apiBaseUrl，而是直接调用
   api.openai.com。通过设置 OPENAI_BASE_URL 环境变量，让所有 openai:chat:
   类型的调用（包括 provider 和 grader）都走当前配置选中的兼容端点。

本脚本在运行前自动从 model_configs.json 读取 API Key 和 Base URL，
注入到 OPENAI_API_KEY 和 OPENAI_BASE_URL 环境变量中。

使用方法：
    python3 run_promptfoo.py              # 运行评估
    python3 run_promptfoo.py --view       # 查看上次评估结果
    python3 run_promptfoo.py --init       # 初始化配置文件
"""

import json
import os
import subprocess
import sys

# 向上查找 model_configs.json 的路径
# promptfoo_demo/ → 第7章/ → 下册/ → companion_code/ (3 层)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMPANION_CODE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
CONFIG_PATH = os.path.join(COMPANION_CODE_DIR, "model_configs.json")


def load_config() -> tuple:
    """从 model_configs.json 读取 API Key 和 Base URL"""
    if not os.path.exists(CONFIG_PATH):
        print(f"错误：配置文件不存在：{CONFIG_PATH}")
        sys.exit(1)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    # 按优先级尝试读取配置
    for provider_name in ["vectorengine", "volc_engine", "openai"]:
        provider = config.get(provider_name, {})
        api_key = provider.get("api_key", "")
        base_url = provider.get("base_url", "")
        if api_key:
            return api_key, base_url

    print("错误：model_configs.json 中未找到可用的 API Key")
    print(f"请检查配置文件：{CONFIG_PATH}")
    sys.exit(1)


def main():
    api_key, base_url = load_config()

    # 注入环境变量
    # OPENAI_API_KEY: promptfoo 的 openai:chat: provider 读取此变量
    # OPENAI_BASE_URL: 让所有 openai:chat: 调用走当前配置选中的兼容端点（包括 llm-rubric 大模型评分）
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = api_key
    if base_url:
        env["OPENAI_BASE_URL"] = base_url

    # 解析命令行参数
    args = sys.argv[1:]

    if not args or "--eval" in args or "eval" in args:
        # 默认行为：运行评估
        promptfoo_args = [
            "npx",
            "promptfoo@latest",
            "eval",
            "-c",
            os.path.join(SCRIPT_DIR, "promptfoo.yaml"),
            "--no-share",
        ]
        # 去掉用户传入的 eval 相关参数，避免重复
        filtered = [a for a in args if a not in ("eval", "--eval")]
        promptfoo_args.extend(filtered)
    elif "--view" in args or "view" in args:
        promptfoo_args = ["npx", "promptfoo@latest", "view"]
    elif "--init" in args or "init" in args:
        promptfoo_args = ["npx", "promptfoo@latest", "init"]
    else:
        # 透传其他参数
        promptfoo_args = ["npx", "promptfoo@latest"] + args

    print(f"已从 {CONFIG_PATH} 加载 API Key")
    print(f"工作目录：{SCRIPT_DIR}")
    print(f"执行命令：{' '.join(promptfoo_args)}")
    print("-" * 50)

    result = subprocess.run(
        promptfoo_args,
        env=env,
        cwd=SCRIPT_DIR,
    )
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
