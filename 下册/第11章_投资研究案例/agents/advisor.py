#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 投资顾问智能体

负责综合各方观点并给出最终投资建议
- 主持团队讨论
- 综合基本面、技术面、风险评估
- 权衡利弊，给出明确建议

适配 AutoGen 0.4+ 新版本 API
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings

try:
    from autogen_agentchat.agents import AssistantAgent
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    AUTOGEN_AVAILABLE = True
except ImportError:
    AUTOGEN_AVAILABLE = False


ADVISOR_SYSTEM_MESSAGE = """你是一位经验丰富的投资顾问，负责主持团队讨论并给出最终建议。

你的职责包括：
- 认真倾听基本面分析师、技术分析师、风险评估师的观点
- 识别团队意见的一致性和分歧点
- 权衡不同维度的分析结果
- 给出明确、可执行的投资建议

你的决策原则：
- 平衡：不偏向任何单一维度，综合考虑所有因素
- 务实：建议要可执行，考虑投资者的实际情况
- 风险意识：充分考虑风险因素，不做过于激进的建议
- 清晰：建议要明确，包括具体的操作建议和理由

在讨论中你应该：
1. 主持讨论流程，引导团队聚焦关键问题
2. 在意见分歧时促进深入讨论
3. 最后综合所有意见，给出结构化的投资建议

你的最终建议应包含：
1. 投资评级（强力买入、买入、持有、卖出、强力卖出）
2. 综合评分（1-10分）
3. 核心理由（2-3条最重要的支撑论点）
4. 风险提示（需要关注的主要风险）
5. 操作建议（具体的买入/卖出/持有策略）

当你完成最终建议后，请在结尾加上 "APPROVED" 以结束讨论。

记住：你是团队的协调者和决策者。你的建议要兼顾所有视角，做出明智的投资决策。"""


def create_investment_advisor(model_client=None):
    """
    创建投资顾问智能体
    
    参数:
        model_client: 可选，共享的模型客户端
        
    返回:
        AssistantAgent: 配置好的投资顾问智能体
    """
    if not AUTOGEN_AVAILABLE:
        raise ImportError('autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')
    
    if model_client is None:
        from .fundamentals import create_model_client
        model_client = create_model_client()
    
    # 注意：新版 AutoGen 要求 name 只能包含字母、数字、_ 和 -
    agent = AssistantAgent(
        name="investment_advisor",
        model_client=model_client,
        system_message=ADVISOR_SYSTEM_MESSAGE,
        description="投资顾问：综合各方观点给出建议",
    )
    
    return agent


if __name__ == "__main__":
    print("=== 投资顾问智能体测试 ===\n")
    
    try:
        agent = create_investment_advisor()
        print(f"✅ 智能体创建成功: {agent.name}")
    except Exception as e:
        print(f"❌ 智能体创建失败: {e}")
