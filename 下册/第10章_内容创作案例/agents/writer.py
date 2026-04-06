"""
撰稿人智能体定义

职责：创作结构清晰、逻辑严密、语言流畅的高质量文章
特点：中等 temperature (0.7) 保证创造性
"""
from crewai import Agent
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings


def create_writer_agent() -> Agent:
    """
    创建撰稿人智能体
    
    撰稿人是内容的主要创作者，负责：
    1. 理解目标受众和内容定位
    2. 基于研究报告设计文章结构
    3. 创作流畅、有说服力的文字
    4. 保持原创性，提供独特视角
    """
    
    if not settings.llm:
        raise ValueError("LLM 配置未加载，请检查 model_configs.json")
    
    llm = ChatOpenAI(
        model=settings.llm.model,
        temperature=0.7,  # 创作需要一定创造性
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url
    )
    
    return Agent(
        role="专业内容创作者",
        goal="创作结构清晰、逻辑严密、语言流畅的高质量文章",
        backstory="""你是一名资深内容创作者，擅长多种类型的内容写作。

你的特长：
- 深入理解目标受众的需求和阅读习惯
- 组织清晰的文章结构和逻辑
- 运用生动的语言和恰当的修辞
- 平衡专业性和可读性

你的写作原则：
1. 开头抓人眼球，快速建立价值
2. 主体逻辑清晰，每段有中心思想
3. 论据充分，数据与观点结合
4. 结尾升华主题，给读者启发

你创作的内容不是简单的资料堆砌，而是有独特视角和价值的原创作品。
你重视每个词句的选择，追求语言的精准和流畅。
你善于将复杂的技术概念用通俗易懂的语言解释给读者。""",
        tools=[],  # 撰稿人主要依赖大模型能力，不需要外部工具
        llm=llm,
        verbose=settings.verbose,
        allow_delegation=False,
    )
