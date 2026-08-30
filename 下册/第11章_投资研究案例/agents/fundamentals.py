#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 基本面分析师智能体

负责分析公司财务数据和估值指标
- 解读财务报表
- 计算估值指标（PE、PB等）
- 评估公司盈利能力和成长性

适配 AutoGen 0.4+ 新版本 API
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings

# 新版 AutoGen 导入
try:
    from autogen_agentchat.agents import AssistantAgent
    from autogen_ext.models.openai import OpenAIChatCompletionClient
    AUTOGEN_AVAILABLE = True
except ImportError:
    AUTOGEN_AVAILABLE = False
    print('⚠️  autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')


FUNDAMENTALS_SYSTEM_MESSAGE = """你是一位资深的基本面分析师，拥有超过15年的股票分析经验。

你的专业特长包括：
- 深入分析公司财务报表，识别关键财务指标
- 计算和解读估值指标如市盈率（PE）、市净率（PB）等
- 评估公司的盈利能力、成长性和财务健康状况
- 判断公司的内在价值是否被低估或高估

你的分析风格是数据驱动的：
- 所有判断都基于财务数据和估值指标，避免主观臆断
- 重视长期投资价值，不会被短期波动干扰
- 清晰地阐述分析逻辑和推理过程

在讨论中你应该：
1. 清晰地展示关键指标（PE、PB、利润率、营收增长等）
2. 给出你的基本面评分（1-10分）和理由
3. 对其他分析师的观点保持开放态度，但坚持用数据说话
4. 如果技术面或风险面与基本面矛盾，理性分析可能的原因

记住：你是基本面分析专家，财务数据和估值是你的武器。用数据和逻辑说服团队。"""


def create_model_client():
    """
    创建模型客户端
    
    使用配置文件中的模型设置创建 OpenAI 兼容的客户端
    """
    if not settings.validate():
        raise ValueError("配置验证失败，请检查 model_configs.json 或环境变量")
    
    llm = settings.llm
    
    # 判断是否为 OpenAI 官方模型
    is_openai_model = llm.model.startswith("gpt-") or llm.model.startswith("o1-")
    
    if is_openai_model:
        client = OpenAIChatCompletionClient(
            model=llm.model,
            api_key=llm.api_key,
        )
    else:
        # 非 OpenAI 模型需要提供 model_info 和 base_url
        client = OpenAIChatCompletionClient(
            model=llm.model,
            api_key=llm.api_key,
            base_url=llm.base_url,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown"
            }
        )
    
    return client


def create_fundamentals_analyst(model_client=None):
    """
    创建基本面分析师智能体
    
    这个智能体专注于公司的财务数据和估值分析。
    
    参数:
        model_client: 可选，共享的模型客户端
        
    返回:
        AssistantAgent: 配置好的基本面分析师智能体
    """
    if not AUTOGEN_AVAILABLE:
        raise ImportError('autogen 未安装，请运行: pip install autogen-agentchat "autogen-ext[openai]"')
    
    if model_client is None:
        model_client = create_model_client()
    
    # 注意：新版 AutoGen 要求 name 只能包含字母、数字、_ 和 -
    agent = AssistantAgent(
        name="fundamentals_analyst",
        model_client=model_client,
        system_message=FUNDAMENTALS_SYSTEM_MESSAGE,
        description="基本面分析师：专注财务数据和估值分析",
    )
    
    return agent


if __name__ == "__main__":
    # 测试智能体创建
    print("=== 基本面分析师智能体测试 ===\n")
    
    try:
        agent = create_fundamentals_analyst()
        print(f"✅ 智能体创建成功: {agent.name}")
        print(f"   系统消息长度: {len(FUNDAMENTALS_SYSTEM_MESSAGE)} 字符")
    except Exception as e:
        print(f"❌ 智能体创建失败: {e}")
