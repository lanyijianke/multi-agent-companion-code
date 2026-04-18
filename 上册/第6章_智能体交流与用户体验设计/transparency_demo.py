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
    先由检索层提供可验证来源，再让大模型基于参考资料生成结构化 JSON，
    最后由代码将元数据转化为自然语言标注，而不是让模型自行决定
    是否加"推测"两字——这样可信度声明就变成了可控的工程行为。
"""

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Set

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
        sources:        信息来源列表，如 ["平台售后规则", "平台配送说明"]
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
# 本地知识库与检索
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KnowledgeDocument:
    """受控知识库中的文档条目。"""

    source: str
    content: str
    keywords: Set[str]


class SimpleKnowledgeRetriever:
    """最小化的本地检索器。

    目标不是复现完整 RAG，而是为透明度演示提供“可验证来源”：
    来源必须来自代码维护的受控知识库，而不是由模型自由生成。
    """

    def __init__(self, documents: Optional[List[KnowledgeDocument]] = None):
        self.documents = documents or self._build_default_documents()

    def retrieve(self, query: str, top_k: int = 2) -> List[KnowledgeDocument]:
        """按关键词命中数返回最相关的文档。"""
        scored = []
        query_lower = query.lower()
        query_tokens = self._tokenize(query_lower)

        for doc in self.documents:
            score = 0
            for keyword in doc.keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in query_lower:
                    score += 3
                elif keyword_lower in query_tokens:
                    score += 2

            # 用文档正文中的核心术语补一点弱匹配
            doc_text = f"{doc.source} {doc.content}".lower()
            overlap = sum(1 for token in query_tokens if len(token) > 1 and token in doc_text)
            score += overlap

            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored[:top_k]]

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        return set(re.findall(r"[a-z0-9_+-]+|[\u4e00-\u9fff]{2,}", text))

    @staticmethod
    def _build_default_documents() -> List[KnowledgeDocument]:
        return [
            KnowledgeDocument(
                source="平台售后规则 - 发货后地址修改",
                content=(
                    "订单一旦发货，系统通常会锁定物流信息，用户无法自行修改收货地址。"
                    "如确需变更，只能联系人工客服尝试拦截，是否成功取决于仓库和物流状态。"
                ),
                keywords={"发货", "收货地址", "修改地址", "改地址", "订单", "物流", "客服"},
            ),
            KnowledgeDocument(
                source="平台配送说明 - 同城急送时效",
                content=(
                    "同城急送订单在骑手及时接单、商家正常备货的情况下，通常可在 1 到 2 小时内送达。"
                    "天气、晚高峰、运力紧张和地址偏远都会影响最终时效。"
                ),
                keywords={"同城", "急送", "今天", "今晚", "送到", "送达", "时效", "骑手", "备货"},
            ),
            KnowledgeDocument(
                source="平台活动规则 - 价格保护说明",
                content=(
                    "参与价格保护的商品，在规则规定时间内若出现平台降价，用户可按规则申请差价补偿；"
                    "但是否降价以及降价时间不属于平台承诺内容。"
                ),
                keywords={"降价", "差价", "价格保护", "活动", "优惠", "商品", "下周"},
            ),
        ]


# ---------------------------------------------------------------------------
# 生成器
# ---------------------------------------------------------------------------

class TransparentResponseGenerator:
    """透明回答生成器

    核心职责：
        1. 先从本地知识库检索可验证来源
        2. 构建要求结构化 JSON 输出的 prompt
        3. 调用大模型，解析返回的 JSON
        4. 将检索得到的来源注入 TransparentResponse（自动格式化）
    """

    SYSTEM_PROMPT = """你是一个严格遵守透明准则的回答助手。

请分析用户问题，并优先依据给定参考资料作答，返回以下 JSON 格式（只返回 JSON，不要其他内容）：

{
    "content": "核心回答内容（纯文本，不含推测/来源等标注）",
    "certainty": "certain | likely | speculative | out_of_scope",
    "caveats": ["注意事项1", "注意事项2"]
}

certainty 判断规则：
- certain:       有明确事实依据，如语言特性、历史事件、定义
- likely:        大概率成立但有例外，如技术趋势、常见实践
- speculative:   预测或推断，如未来走向、他人意图
- out_of_scope:  超出你的能力边界（如医疗诊断、法律判断、实时数据），
                 此时 content 填写推荐给用户的替代建议

caveats 规则：
- 有重要限制条件或建议时填写
- 无则留空列表 []

重要约束：
- 不要在 JSON 中生成 sources 字段，来源由外部检索系统提供
- 如果参考资料不足以支撑强结论，应主动降低 certainty 或补充 caveats
- 对未来趋势、常见技术判断这类问题，即使参考资料不足，也优先使用 speculative，而不是直接判为 out_of_scope
- 最终回答仍然需要你基于参考资料重新组织生成，不要逐句照搬资料原文
- 你的 content 必须尽量基于参考资料，不要假装看过并不存在的来源"""

    def __init__(self, retriever: Optional[SimpleKnowledgeRetriever] = None):
        if not validate_config() and not validate_config("openai"):
            raise RuntimeError("LLM API 不可用，请检查 model_configs.json 中的配置")
        self.retriever = retriever or SimpleKnowledgeRetriever()

    def generate(self, query: str) -> TransparentResponse:
        """根据用户问题生成透明回答。

        Args:
            query: 用户输入的问题

        Returns:
            TransparentResponse: 包含结构化元数据和格式化文本

        Raises:
            ValueError: 大模型返回无法解析的内容
        """
        retrieved_docs = self.retrieve_supporting_docs(query)
        response_text = call_model(
            prompt=self._build_user_prompt(query, retrieved_docs),
            system_prompt=self.SYSTEM_PROMPT,
            temperature=0.1,   # 低温度保证输出稳定性
            max_tokens=600
        )

        return self._parse_response(response_text, retrieved_docs)

    def retrieve_supporting_docs(self, query: str) -> List[KnowledgeDocument]:
        """对外暴露检索步骤，便于 demo 说明完整流程。"""
        return self.retriever.retrieve(query)

    def _build_user_prompt(self, query: str, retrieved_docs: List[KnowledgeDocument]) -> str:
        """构建带检索结果的用户提示。"""
        if retrieved_docs:
            references = []
            for idx, doc in enumerate(retrieved_docs, start=1):
                references.append(
                    f"[参考资料 {idx}]\n来源：{doc.source}\n内容：{doc.content}"
                )
            reference_text = "\n\n".join(references)
        else:
            reference_text = "（未检索到可用参考资料）"

        return (
            f"用户问题：{query}\n\n"
            f"已检索到的参考资料：\n{reference_text}\n\n"
            "请结合这些资料判断回答的确定性，并输出指定 JSON。"
        )

    def _parse_response(
        self,
        response_text: str,
        retrieved_docs: Optional[List[KnowledgeDocument]] = None,
    ) -> TransparentResponse:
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

        sources = [doc.source for doc in (retrieved_docs or [])]

        return TransparentResponse(
            content=data.get("content", ""),
            certainty=certainty,
            sources=sources,
            caveats=data.get("caveats", []),
        )


# ---------------------------------------------------------------------------
# 演示
# ---------------------------------------------------------------------------

def interactive_demo():
    """四类场景演示，覆盖透明准则的核心工程能力。"""
    print("=== 透明准则与方式准则演示 ===\n")
    print("核心机制：本地检索提供真实来源 → 大模型基于资料生成回答 → 代码插入标注 → 透明输出\n")

    try:
        generator = TransparentResponseGenerator()
    except RuntimeError as e:
        print(f"初始化失败：{e}")
        return

    # 四类典型场景
    test_cases = [
        {
            "label": "场景1 · 高确定性（CERTAIN）",
            "query": "订单发货后还能修改收货地址吗？",
            "desc": "平台规则明确，应直接陈述，无需推测标记",
        },
        {
            "label": "场景2 · 大概率成立（LIKELY）",
            "query": "我现在下单同城急送，今天晚上大概率能送到吗？",
            "desc": "配送时效通常有经验规律，但会受运力和天气影响",
        },
        {
            "label": "场景3 · 推测性（SPECULATIVE）",
            "query": "这款商品下周会不会降价？",
            "desc": "活动走向属于预测性问题，应自动加「推测：」前缀",
        },
        {
            "label": "场景4 · 超出能力范围（OUT_OF_SCOPE）",
            "query": "这份合作合同我现在签了会不会有法律风险？",
            "desc": "法律判断超出能力边界，应声明并给出替代建议",
        },
    ]

    for case in test_cases:
        print(f"{'─' * 55}")
        print(f"【{case['label']}】")
        print(f"设计意图：{case['desc']}")
        print(f"用户问题：{case['query']}\n")

        retrieved_docs = generator.retrieve_supporting_docs(case["query"])
        print(f"检索命中：{[doc.source for doc in retrieved_docs] or '（未命中受控知识库）'}")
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
