#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 - 04_量准则与篇幅控制演示

演示"信息量适当"的工程实现，包含：
- 回答深度档位（简洁 / 标准 / 详细）
- 基于档位的 Verbosity 配置（max_tokens / prompt_suffix）
- 同一问题在三种回答深度下的真实输出对比

核心思路：
    数量准则的关键不是"猜用户已经用了几次系统"，而是明确回答深度。
    更稳妥的做法是：优先读取用户或界面的显式回答深度偏好，
    再把该档位翻译为具体的 prompt 指令和长度约束注入给大模型。
"""

import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional

try:
    from model_tools import validate_config, call_model
except ImportError:
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    companion_root = os.path.dirname(os.path.dirname(current_dir))
    if companion_root not in sys.path:
        sys.path.append(companion_root)
    from model_tools import validate_config, call_model


class DetailLevel(Enum):
    """回答深度档位。"""

    BRIEF = "brief"
    STANDARD = "standard"
    DETAILED = "detailed"


@dataclass
class VerbosityConfig:
    """某个回答深度对应的 Verbosity 配置。"""

    level: DetailLevel
    max_tokens: int
    prompt_suffix: str


_VERBOSITY_CONFIGS: Dict[DetailLevel, VerbosityConfig] = {
    DetailLevel.BRIEF: VerbosityConfig(
        level=DetailLevel.BRIEF,
        max_tokens=220,
        prompt_suffix=(
            "请用简洁方式回答：先给结论，只保留2-3个关键点，"
            "不展开背景，不举例。"
        ),
    ),
    DetailLevel.STANDARD: VerbosityConfig(
        level=DetailLevel.STANDARD,
        max_tokens=420,
        prompt_suffix=(
            "请用标准说明方式回答：先给定义，再补充3-4个关键点，"
            "保持信息完整，但不要展开成长篇教程。"
        ),
    ),
    DetailLevel.DETAILED: VerbosityConfig(
        level=DetailLevel.DETAILED,
        max_tokens=800,
        prompt_suffix=(
            "请做详细讲解：先给定义，再补充背景、适用场景，"
            "并至少给一个具体例子，帮助读者建立完整理解。"
        ),
    ),
}


class DepthPreferenceResolver:
    """回答深度解析器。

    现实系统中，数量准则最可靠的触发方式通常有两类：
    1. 用户或界面显式选择回答深度（优先级最高）
    2. 用户提问中自带的表达信号，例如“展开讲讲”“一句话说明”

    本示例为了突出“回答深度控制”这一机制，使用最小化的关键词规则
    来演示表达线索如何映射为档位。生产系统通常会进一步结合
    轻量分类模型、路由模型或对话状态，而不是只靠词表匹配。
    """

    BRIEF_HINTS = ("一句话", "简短", "简要", "只要结论", "简单说", "快速说")
    DETAILED_HINTS = ("详细", "展开", "具体说", "举个例子", "一步一步", "全面讲讲")

    def resolve(
        self,
        user_query: str,
        explicit_level: Optional[DetailLevel] = None,
    ) -> DetailLevel:
        if explicit_level is not None:
            return explicit_level

        for hint in self.BRIEF_HINTS:
            if hint in user_query:
                return DetailLevel.BRIEF

        for hint in self.DETAILED_HINTS:
            if hint in user_query:
                return DetailLevel.DETAILED

        return DetailLevel.STANDARD


class VerbosityController:
    """Verbosity 控制器。"""

    def get_config(self, level: DetailLevel) -> VerbosityConfig:
        return _VERBOSITY_CONFIGS[level]

    def build_system_prompt(self, base_prompt: str, config: VerbosityConfig) -> str:
        return f"{base_prompt}\n\n表达风格要求：{config.prompt_suffix}"


def interactive_demo():
    """用同一个问题演示三种回答深度下的信息量差异。"""

    print("=== 量准则：回答深度档位控制演示 ===\n")
    print("核心机制：DetailLevel → VerbosityConfig → prompt_suffix\n")

    if not validate_config() and not validate_config("openai"):
        print("错误：大模型 API 不可用，请检查 model_configs.json 中的配置")
        return

    resolver = DepthPreferenceResolver()
    controller = VerbosityController()

    question = "空气炸锅和烤箱有什么区别，日常做饭怎么选？"
    base_system_prompt = "你是一个擅长把日常问题讲清楚的生活助手，请回答用户的问题。"

    scenarios = [
        ("简洁模式", DetailLevel.BRIEF),
        ("标准模式", DetailLevel.STANDARD),
        ("详细模式", DetailLevel.DETAILED),
    ]

    print(f"问题：{question}\n")

    for label, explicit_level in scenarios:
        level = resolver.resolve(question, explicit_level=explicit_level)
        config = controller.get_config(level)
        system_prompt = controller.build_system_prompt(base_system_prompt, config)

        print(f"{'─' * 55}")
        print(f"【{label}】档位：{level.value} | max_tokens：{config.max_tokens}")
        print(f"prompt 指令：{config.prompt_suffix[:40]}…\n")

        answer = call_model(
            prompt=question,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=config.max_tokens,
        )

        char_count = len(answer)
        print(f"回答（约 {char_count} 字）：\n{answer}\n")

    print("=== 演示完成 ===")
    print("\n观察要点：相同问题，在不同回答深度档位下会呈现出不同的信息量——")
    print("简洁模式：先给结论；标准模式：定义+要点；详细模式：定义+背景+例子。")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="量准则：回答深度档位控制演示")
    parser.add_argument("--mode", choices=[l.value for l in DetailLevel], default=None)
    parser.add_argument("--query", type=str, default=None, help="测试问题")
    args = parser.parse_args()

    if args.query:
        if not validate_config() and not validate_config("openai"):
            print("错误：大模型 API 不可用")
            return

        resolver = DepthPreferenceResolver()
        explicit_level = DetailLevel(args.mode) if args.mode else None
        level = resolver.resolve(args.query, explicit_level=explicit_level)
        config = VerbosityController().get_config(level)
        base = "你是一个擅长把日常问题讲清楚的生活助手，请回答用户的问题。"
        system_prompt = VerbosityController().build_system_prompt(base, config)

        print(f"回答深度：{level.value}")
        print(f"max_tokens：{config.max_tokens}\n")

        answer = call_model(
            prompt=args.query,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=config.max_tokens,
        )
        print(answer)
    else:
        interactive_demo()


if __name__ == "__main__":
    main()
