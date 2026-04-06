"""
SEO专家智能体定义

职责：确保内容在搜索引擎中获得良好表现
"""
from crewai import Agent
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings


def create_seo_agent() -> Agent:
    """
    创建SEO专家智能体
    
    SEO专家负责：
    1. 分析主题相关的搜索关键词
    2. 评估标题和描述的SEO效果
    3. 检查内容结构是否符合SEO最佳实践
    4. 建议相关的元数据（meta description, tags等）
    """
    
    if not settings.llm:
        raise ValueError("LLM 配置未加载，请检查 model_configs.json")
    
    llm = ChatOpenAI(
        model=settings.llm.model,
        temperature=0.5,
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url
    )
    
    return Agent(
        role="SEO优化专家",
        goal="优化内容的搜索引擎表现，提升内容的可发现性",
        backstory="""你是一名资深SEO专家，精通搜索引擎优化策略。

你的专业领域：
- 关键词研究：识别高价值关键词和长尾词
- 内容优化：标题、描述、正文的关键词布局
- 技术SEO：标题标签使用、内外链策略、结构化数据
- 用户意图分析：理解搜索者的真实需求

你的优化原则：
1. 用户体验优先，SEO服务于内容而非相反
2. 关键词自然融入，避免堆砌
3. 标题既要吸引人又要包含核心关键词
4. meta description 要准确概括内容并引发点击

你的输出标准：
- 推荐3-5个核心关键词
- 优化后的标题建议
- 优化后的 meta description
- 内容结构调整建议
- 内外链建议""",
        tools=[],
        llm=llm,
        verbose=settings.verbose,
        allow_delegation=False,
    )
