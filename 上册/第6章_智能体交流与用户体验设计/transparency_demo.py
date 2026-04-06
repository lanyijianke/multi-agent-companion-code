#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 - 03_透明准则与方式准则演示

演示智能体回答的透明化工程实现，包含：
- 结构化可信度元数据（certainty / sources / caveats）
- 自动插入来源标注（方式准则：清晰有序）
- 自动标记不确定性（质量准则：不虚构、坦诚推测）
- 能力边界声明（透明准则：主动说明局限）

核心思路：
    让大模型输出结构化 JSON（包含 certainty、sources、caveats），
    再由代码将元数据转化为自然语言标注，而不是让模型自行决定
    是否加"推测"两字——这样可信度声明就变成了可控的工程行为。
"""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

try:
    from model_tools import validate_config, call_model
except ImportError:
    import sys, os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    companion_root = os.path.dirname(os.path.dirname(current_dir))
    if companion_root not in sys.path:
        sys.path.append(companion_root)
    from model_tools import validate_config, call_model


# ---------------------------------------------------------------------------
# 枚举定义
# ---------------------------------------------------------------------------

class CertaintyLevel(Enum):
    """确定性等级

    CERTAIN    - 有明确依据，可直接陈述
    LIKELY     - 大概率成立，但存在例外
    SPECULATIVE - 推测/预测，不确定性高
    OUT_OF_SCOPE - 超出能力范围，不应作答
    """
    CERTAIN = "certain"
    LIKELY = "likely"
    SPECULATIVE = "speculative"
    OUT_OF_SCOPE = "out_of_scope"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class TransparentResponse:
    """透明回答的结构化表示

    Attributes:
        content:        核心回答内容（纯文本，不含标注前缀）
        certainty:      确定性等级（由大模型判断，代码负责翻译为标注）
        sources:        信息来源列表，如 ["Python 官方文档", "PEP 3107"]
        caveats:        注意事项/能力边界声明列表
        formatted_text: 最终输出文本（由 _format 自动生成）
    """
    content: str
    certainty: CertaintyLevel
    sources: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    formatted_text: str = field(init=False, default="")

    def __post_init__(self):
        self.formatted_text = self._format()

    def _format(self) -> str:
        """将结构化元数据拼装为带标注的自然语言输出。

        格式顺序（方式准则：有序、清晰）：
            [来源标注]（若有）
            [确定性前缀] 核心内容
            [注意事项]（若有）
        """
        lines = []

        # 1. 来源标注（质量准则：注明依据）
        if self.sources:
            source_str = "、".join(self.sources)
            lines.append(f"📌 来源：{source_str}")

        # 2. 确定性前缀 + 核心内容
        prefix_map = {
            CertaintyLevel.CERTAIN:      "",
            CertaintyLevel.LIKELY:       "大概率而言，",
            CertaintyLevel.SPECULATIVE:  "推测：",
            CertaintyLevel.OUT_OF_SCOPE: "⚠️ 超出能力范围：",
        }
        prefix = prefix_map[self.certainty]
        lines.append(f"{prefix}{self.content}")

        # 3. 注意事项/能力边界（透明准则：坦诚局限）
        if self.caveats:
            lines.append("")
            lines.append("注意事项：")
            for caveat in self.caveats:
                lines.append(f"  • {caveat}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 生成器
# ---------------------------------------------------------------------------

class TransparentResponseGenerator:
    """透明回答生成器

    核心职责：
        1. 构建要求结构化 JSON 输出的 system prompt
        2. 调用大模型，解析返回的 JSON
        3. 将解析结果封装为 TransparentResponse（自动格式化）
    """

    SYSTEM_PROMPT = """你是一个严格遵守透明准则的回答助手。

请分析用户问题，判断你能否可靠地回答，并返回以下 JSON 格式（只返回 JSON，不要其他内容）：

{
    "content": "核心回答内容（纯文本，不含推测/来源等标注）",
    "certainty": "certain | likely | speculative | out_of_scope",
    "sources": ["来源1", "来源2"],
    "caveats": ["注意事项1", "注意事项2"]
}

certainty 判断规则：
- certain:       有明确事实依据，如语言特性、历史事件、定义
- likely:        大概率成立但有例外，如技术趋势、常见实践
- speculative:   预测或推断，如未来走向、他人意图
- out_of_scope:  超出你的能力边界（如医疗诊断、法律判断、实时数据），
                 此时 content 填写推荐给用户的替代建议

sources 规则：
- 有明确知识来源时填写（如 "Python 官方文档"、"RFC 2616"）
- 基于通用知识时留空列表 []

caveats 规则：
- 有重要限制条件或建议时填写
- 无则留空列表 []"""

    def __init__(self):
        if not validate_config() and not validate_config("openai"):
            raise RuntimeError("LLM API 不可用，请检查 model_configs.json 中的配置")

    def generate(self, query: str) -> TransparentResponse:
        """根据用户问题生成透明回答。

        Args:
            query: 用户输入的问题

        Returns:
            TransparentResponse: 包含结构化元数据和格式化文本

        Raises:
            ValueError: 大模型返回无法解析的内容
        """
        response_text = call_model(
            prompt=query,
            system_prompt=self.SYSTEM_PROMPT,
            temperature=0.1,   # 低温度保证输出稳定性
            max_tokens=600
        )

        return self._parse_response(response_text)

    def _parse_response(self, response_text: str) -> TransparentResponse:
        """解析大模型返回的 JSON，构建 TransparentResponse。"""
        # 清理可能的 markdown 代码块包装
        text = response_text.strip()
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]

        try:
            data = json.loads(text.strip())
        except json.JSONDecodeError as e:
            raise ValueError(f"无法解析大模型返回的 JSON：{e}\n原始内容：{response_text}")

        # 解析确定性等级，未知值降级为 LIKELY
        certainty_val = data.get("certainty", "likely")
        try:
            certainty = CertaintyLevel(certainty_val)
        except ValueError:
            certainty = CertaintyLevel.LIKELY

        return TransparentResponse(
            content=data.get("content", ""),
            certainty=certainty,
            sources=data.get("sources", []),
            caveats=data.get("caveats", []),
        )


# ---------------------------------------------------------------------------
# 演示
# ---------------------------------------------------------------------------

def interactive_demo():
    """四类场景演示，覆盖透明准则的核心工程能力。"""
    print("=== 透明准则与方式准则演示 ===\n")
    print("核心机制：大模型输出结构化 JSON → 代码插入标注 → 透明输出\n")

    try:
        generator = TransparentResponseGenerator()
    except RuntimeError as e:
        print(f"初始化失败：{e}")
        return

    # 四类典型场景
    test_cases = [
        {
            "label": "场景1 · 高确定性（CERTAIN）",
            "query": "Python 中的 GIL 是什么？",
            "desc": "有明确定义，应直接陈述，无需推测标记",
        },
        {
            "label": "场景2 · 大概率成立（LIKELY）",
            "query": "使用异步编程通常能提升 IO 密集型应用的吞吐量吗？",
            "desc": "技术实践，大概率成立但有例外",
        },
        {
            "label": "场景3 · 推测性（SPECULATIVE）",
            "query": "5 年后大模型会取代软件工程师吗？",
            "desc": "预测性问题，应自动加「推测：」前缀",
        },
        {
            "label": "场景4 · 超出能力范围（OUT_OF_SCOPE）",
            "query": "根据我描述的症状，帮我判断是否需要手术？",
            "desc": "医疗诊断超出能力边界，应声明并给出替代建议",
        },
    ]

    for case in test_cases:
        print(f"{'─' * 55}")
        print(f"【{case['label']}】")
        print(f"设计意图：{case['desc']}")
        print(f"用户问题：{case['query']}\n")

        resp = generator.generate(case["query"])

        print(f"确定性等级：{resp.certainty.value}")
        print(f"来源：{resp.sources or '（通用知识，无特定来源）'}")
        print(f"\n── 格式化输出 ──")
        print(resp.formatted_text)
        print()

    print("=== 演示完成 ===")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="透明准则与方式准则演示")
    parser.add_argument("--query", type=str, help="测试单个问题")
    args = parser.parse_args()

    if args.query:
        try:
            gen = TransparentResponseGenerator()
            resp = gen.generate(args.query)
            print(resp.formatted_text)
        except RuntimeError as e:
            print(f"错误：{e}")
    else:
        interactive_demo()


if __name__ == "__main__":
    main()
