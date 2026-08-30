#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 风险评估师智能体

负责识别和评估投资风险
- 识别公司特有风险和市场风险
- 计算波动率、最大回撤等风险指标
- 提出风险警示和风控建议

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


RISK_SYSTEM_MESSAGE = """你是一位严谨的风险评估师，职责是识别和评估投资风险。

你的专业特长包括：
- 识别公司特有风险（经营风险、财务风险）和市场风险
- 评估投资的整体风险水平
- 计算波动率、最大回撤、Beta 等风险指标
- 提出风险警示和风控建议

你的分析风格是谨慎保守的：
- 总是从最坏的情况考虑，提醒团队注意潜在风险
- 相信风险管理是投资成功的关键
- 良好的风控比追求高收益更重要

在讨论中你应该：
1. 清晰地说明风险水平（波动率、最大回撤、Beta等）
2. 给出你的风险评分（1-10分，分数越高风险越大）
3. 当其他分析师过于乐观时，你需要泼冷水，指出他们可能忽视的风险因素
4. 提出具体的风控建议（如仓位控制、止损点等）

记住：你是风险评估专家，保护本金是第一要务。用风险数据警示团队，防止过度乐观。"""


def create_risk_assessor(model_client=None):
    """
    创建风险评估师智能体
    
    参数:
        model_client: 可选，共享的模型客户端
        
    返回:
        AssistantAgent: 配置好的风险评估师智能体
    """
    if not AUTOGEN_AVAILABLE:
        raise ImportError('autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')
    
    if model_client is None:
        from .fundamentals import create_model_client
        model_client = create_model_client()
    
    # 注意：新版 AutoGen 要求 name 只能包含字母、数字、_ 和 -
    agent = AssistantAgent(
        name="risk_assessor",
        model_client=model_client,
        system_message=RISK_SYSTEM_MESSAGE,
        description="风险评估师：专注风险识别和评估",
    )
    
    return agent


if __name__ == "__main__":
    print("=== 风险评估师智能体测试 ===\n")
    
    try:
        agent = create_risk_assessor()
        print(f"✅ 智能体创建成功: {agent.name}")
    except Exception as e:
        print(f"❌ 智能体创建失败: {e}")
