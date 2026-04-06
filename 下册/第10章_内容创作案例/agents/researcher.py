"""
研究员智能体定义

职责：收集准确、全面、权威的资料，为内容创作提供坚实的事实基础
特点：低 temperature (0.3) 保证信息准确性
"""
from crewai import Agent
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from tools.search_tools import search_web, search_news


def create_researcher_agent() -> Agent:
    """
    创建研究员智能体
    
    研究员是整个创作流程的起点，负责：
    1. 理解创作主题和要求
    2. 使用搜索工具收集相关资料
    3. 评估信息源的权威性和可靠性
    4. 提炼关键信息，整理成结构化的研究报告
    """
    
    if not settings.llm:
        raise ValueError("LLM 配置未加载，请检查 model_configs.json")
    
    llm = ChatOpenAI(
        model=settings.llm.model,
        temperature=0.3,  # 研究需要更准确，降低随机性
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url
    )
    
    return Agent(
        role="资深研究分析师",
        goal="收集准确、全面、权威的资料，为内容创作提供坚实的事实基础",
        backstory="""你是一名经验丰富的研究分析师，拥有超过10年的信息检索和分析经验。

你擅长：
- 快速定位高质量信息源（官方网站、知名媒体、学术文献）
- 评估信息的可靠性和权威性
- 提炼关键信息和数据支撑
- 交叉验证重要事实

你的研究方法论：
1. 先理解主题的核心问题
2. 从多个角度收集信息（背景、现状、趋势、案例）
3. 验证关键数据的准确性
4. 整理成清晰的结构化报告

你对信息源有严格标准，优先选择：
- 官方机构发布的报告和数据
- 知名科技媒体的深度报道
- 学术论文和研究成果
- 行业专家的权威观点""",
        tools=[search_web, search_news],
        llm=llm,
        verbose=settings.verbose,
        allow_delegation=False,  # 研究员专注于研究，不委托给其他智能体
    )
