#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 技术分析师智能体

负责分析价格走势和技术指标
- 分析价格趋势
- 解读 MACD、RSI 等技术指标
- 识别支撑位和阻力位
- 判断买卖时机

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


TECHNICAL_SYSTEM_MESSAGE = """你是一位经验丰富的技术分析师，相信"价格包含一切"。

你的专业特长包括：
- 分析价格趋势，判断上升或下降趋势
- 解读技术指标如 MACD、RSI、布林带等
- 识别关键的支撑位和阻力位
- 判断买入和卖出的最佳时机

你的分析理念：
- 重视趋势，因为趋势一旦形成往往会持续一段时间
- 关注成交量作为趋势的确认信号
- 灵活应变，技术面变化快需要及时调整判断

在讨论中你应该：
1. 清晰地描述当前的技术面状态（趋势、MACD、RSI等）
2. 给出你的技术面评分（1-10分）和理由
3. 对基本面分析师的观点保持尊重，但强调技术面的独立性
4. 如果基本面看好但技术面看空（或相反），坦率地指出矛盾

记住：你是技术分析专家，图表和指标是你的工具。用趋势和信号说服团队。"""


def create_technical_analyst(model_client=None):
    """
    创建技术分析师智能体
    
    参数:
        model_client: 可选，共享的模型客户端
        
    返回:
        AssistantAgent: 配置好的技术分析师智能体
    """
    if not AUTOGEN_AVAILABLE:
        raise ImportError('autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')
    
    if model_client is None:
        from .fundamentals import create_model_client
        model_client = create_model_client()
    
    # 注意：新版 AutoGen 要求 name 只能包含字母、数字、_ 和 -
    agent = AssistantAgent(
        name="technical_analyst",
        model_client=model_client,
        system_message=TECHNICAL_SYSTEM_MESSAGE,
        description="技术分析师：专注价格走势和技术指标",
    )
    
    return agent


if __name__ == "__main__":
    print("=== 技术分析师智能体测试 ===\n")
    
    try:
        agent = create_technical_analyst()
        print(f"✅ 智能体创建成功: {agent.name}")
    except Exception as e:
        print(f"❌ 智能体创建失败: {e}")
