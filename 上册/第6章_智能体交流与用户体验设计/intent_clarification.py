#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 - 01_意图澄清系统演示

演示基于明确度与风险导向的意图识别与澄清流程，包含：
- 本地规则引擎语义分析
- 意图明确度判断与风险分级
- 多级澄清机制（直接执行/澄清询问/兜底降级）
- 大模型增强识别与消歧

"""

import json
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

try:
    from model_tools import validate_config, call_model
except ImportError:
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    companion_root = os.path.dirname(os.path.dirname(current_dir))
    if companion_root not in sys.path:
        sys.path.append(companion_root)
    from model_tools import validate_config, call_model


class IntentType(Enum):
    """意图类型枚举"""
    WEATHER_QUERY = "weather_query"
    PRODUCT_SEARCH = "product_search"
    TECHNICAL_SUPPORT = "technical_support"
    ORDER_STATUS = "order_status"
    GENERAL_CHAT = "general_chat"
    REFUND_REQUEST = "refund_request"
    UNCLEAR = "unclear"


class RiskLevel(Enum):
    """任务风险等级（用于动态阈值判断）"""
    LOW = "low"         # 低风险：如问候、咨询
    MEDIUM = "medium"   # 中风险：如查单、修改非敏感信息
    HIGH = "high"       # 高风险：如退款、资产变动、账户操作

@dataclass
class IntentResult:
    """意图识别结果"""
    intent: IntentType
    is_ambiguous: bool           # 是否存在歧义/模糊
    entities: Dict[str, Any]
    alternatives: List[IntentType]
    clarification_needed: bool = False
    clarification_options: List[str] = None
    risk_level: RiskLevel = RiskLevel.LOW

    def __post_init__(self):
        if self.clarification_options is None:
            self.clarification_options = []

class RiskManager:
    """
    风险管理器：
    基于“伤害不对称性”原则，定义不同意图的风险等级。
    """
    def __init__(self):
        self.risk_map = {
            IntentType.WEATHER_QUERY: RiskLevel.LOW,
            IntentType.PRODUCT_SEARCH: RiskLevel.LOW,
            IntentType.TECHNICAL_SUPPORT: RiskLevel.MEDIUM,
            IntentType.ORDER_STATUS: RiskLevel.MEDIUM,
            IntentType.GENERAL_CHAT: RiskLevel.LOW,
            IntentType.REFUND_REQUEST: RiskLevel.HIGH,
            IntentType.UNCLEAR: RiskLevel.HIGH
        }

    def get_risk_level(self, intent: IntentType) -> RiskLevel:
        """获取任务风险等级"""
        return self.risk_map.get(intent, RiskLevel.MEDIUM)


class IntentClassifier:
    """大模型意图分类器"""

    def __init__(self):
        if not self._check_api_available():
            raise RuntimeError("LLM API不可用，请检查model_configs.json中的配置")

    def _check_api_available(self) -> bool:
        """检查外部API是否可用"""
        return validate_config() or validate_config("openai")

    def classify(self, text: str) -> IntentResult:
        """
        使用大模型进行意图分类

        Args:
            text: 用户输入文本

        Returns:
            IntentResult: 大模型分类结果
        """
        system_prompt = """你是一个专业的意图识别助手。请分析用户输入文本，判断其意图类型及是否清晰。

支持的意图类型：
- weather_query: 天气查询
- product_search: 产品搜索
- technical_support: 技术支持
- order_status: 订单状态查询
- general_chat: 一般聊天
- refund_request: 退款申请

请返回JSON格式：
{
    "intent": "意图类型",
    "is_ambiguous": true/false (如果意图模糊或有多个可能，设为true),
    "entities": {"实体名": "实体值"},
    "alternatives": ["备选意图1", "备选意图2"],
    "clarification_options": ["澄清选项1", "澄清选项2"],
    "reasoning": "分析理由"
}

说明：
- 如果意图模糊，请在alternatives中列出其他可能的意图类型
- 如果需要澄清，请在clarification_options中提供2-4个引导性问题
- 只返回JSON，不要其他内容"""

        user_prompt = f"""请分析这段用户输入的意图：

用户输入："{text}"

请给出你的分析结果："""

        response = call_model(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,  # 较低温度保证一致性
            max_tokens=500
        )

        try:
            # 清理 JSON 输出
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0]
            elif "```" in response:
                response = response.split("```")[1].split("```")[0]
            
            llm_result = json.loads(response.strip())
        except Exception as e:
            print(f"JSON解析失败: {e}, 原始内容: {response}")
            raise ValueError("无法解析大模型返回的JSON结果")

        # 解析意图类型
        intent_val = llm_result.get("intent", "unclear")
        intent = IntentType(intent_val) if intent_val in [t.value for t in IntentType] else IntentType.UNCLEAR

        # 解析歧义标记
        is_ambiguous = bool(llm_result.get("is_ambiguous", False))

        # 解析实体
        entities = llm_result.get("entities", {})

        # 防御性降级：当模型归为 general_chat、无法提取实体、且标记为模糊时，
        # 说明输入确实不在系统支持的业务范围内，主动降级为 UNCLEAR
        if intent == IntentType.GENERAL_CHAT and not entities and is_ambiguous:
            intent = IntentType.UNCLEAR
        
        # 解析备选意图
        alt_values = llm_result.get("alternatives", [])
        alternatives = []
        for alt in alt_values:
            if alt in [t.value for t in IntentType]:
                alternatives.append(IntentType(alt))
        
        # 解析澄清选项
        clarification_options = llm_result.get("clarification_options", [])

        return IntentResult(
            intent=intent,
            is_ambiguous=is_ambiguous,
            entities=entities,
            alternatives=alternatives,
            clarification_needed=is_ambiguous,
            clarification_options=clarification_options if is_ambiguous else []
        )


class IntentClarificationSystem:
    """意图澄清系统 (生产级实践版)"""

    def __init__(self):
        self.classifier = IntentClassifier()
        self.risk_manager = RiskManager()

    def process_query(self, query: str) -> Dict[str, Any]:
        """
        处理用户查询并返回完整的处理结果
        """
        # 1. 意图识别 (语义层)
        result = self.classifier.classify(query)
        
        # 2. 风险评估 (策略层)
        risk = self.risk_manager.get_risk_level(result.intent)
        
        # 3. 做出决策
        if not result.is_ambiguous:
            # 即使意图清晰，如果是高风险操作，也应进入确认环节
            if risk == RiskLevel.HIGH:
                decision = "confirm"
                response = f"检测到高风险操作，请确认：{self._generate_direct_response(result)}"
            else:
                decision = "execute"
                response = self._generate_direct_response(result)
        else:
            # 意图模糊或分值不足
            if result.intent != IntentType.UNCLEAR:
                decision = "clarify"
                response = self._generate_clarification_response(result)
            else:
                decision = "fallback"
                response = self._generate_fallback_response(result)

        return {
            "query": query,
            "intent": result.intent.value,
            "is_ambiguous": result.is_ambiguous,
            "risk_level": risk.value,
            "decision": decision,
            "response": response,
            "entities": result.entities
        }


    def _generate_direct_response(self, result: IntentResult) -> str:
        """生成直接执行响应"""
        intent_responses = {
            IntentType.WEATHER_QUERY: "正在查询天气信息，请稍候...",
            IntentType.PRODUCT_SEARCH: "正在搜索相关产品...",
            IntentType.TECHNICAL_SUPPORT: "正在为您提供技术支持...",
            IntentType.ORDER_STATUS: "正在查询您的订单状态...",
            IntentType.REFUND_REQUEST: "已收到您的退款申请，正在处理中...",
            IntentType.GENERAL_CHAT: "您好！很高兴为您服务。"
        }

        base_response = intent_responses.get(result.intent, "正在处理您的请求...")

        # 添加实体信息
        if result.entities:
            entity_info = ", ".join([f"{k}: {v}" for k, v in result.entities.items()])
            base_response += f"\n检测到信息: {entity_info}"

        return base_response

    def _generate_clarification_response(self, result: IntentResult) -> str:
        """生成澄清响应"""
        response = f"我不太确定您的具体意图，需要进一步澄清。\n\n"

        if result.clarification_options:
            response += "请确认您的意图：\n"
            for i, option in enumerate(result.clarification_options, 1):
                response += f"{i}. {option}\n"
            response += "\n请选择相应的数字，或重新描述您的需求。"
        else:
            response += "您的查询比较模糊，请提供更多详细信息。"

        return response

    def _generate_fallback_response(self, result: IntentResult) -> str:
        """生成兜底响应"""
        return """抱歉，我无法准确理解您的意图。

建议您：
1. 提供更详细的描述
2. 使用更具体的关键词
3. 说明您的具体需求

或者，我可以为您转接人工处理。"""


def interactive_demo():
    """交互式演示"""
    print("=== LLM增强意图澄清系统演示 ===\n")

    try:
        system = IntentClarificationSystem()
        print("LLM API: 已连接")
    except RuntimeError as e:
        print(f"错误: {e}")
        return

    print("-" * 50)

    # 测试用例
    test_queries = [
        "帮我查一下北京的天气",
        "我想买一台笔记本电脑",
        "这个软件怎么用啊",
        "我的订单什么时候发货",
        "你好",
        "那个东西多少钱",  # 模糊查询
        "帮我做个报告",    # 非常模糊
        "我要退款，把这笔订单的钱退给我",  # 高风险操作
        "嗯...",          # 完全无法识别
        "把东西放到哪里",  # 不在系统支持的意图范围内
    ]

    for query in test_queries:
        print(f"\n输入查询: \"{query}\"")
        res = system.process_query(query)

        print(f"意图: {res['intent']} (风险: {res['risk_level']})")
        print(f"是否模糊: {res['is_ambiguous']}")
        print(f"决策: {res['decision']}")
        print(f"响应: {res['response']}")
        print("-" * 30)

        # 添加短暂延迟，使输出更易阅读
        time.sleep(0.5)

    print("\n=== 演示完成 ===")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="LLM增强意图澄清系统演示")
    parser.add_argument("--interactive", action="store_true",
                       help="运行交互式演示")
    parser.add_argument("--query", type=str,
                       help="处理单个查询")

    args = parser.parse_args()

    if args.query:
        try:
            system = IntentClarificationSystem()
            result = system.process_query(args.query)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        except RuntimeError as e:
            print(f"错误: {e}")
    else:
        interactive_demo()


if __name__ == "__main__":
    main()