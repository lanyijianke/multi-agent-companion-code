"""
编辑智能体定义

职责：从多个维度审核和优化内容质量
特点：客观严谨，提供建设性反馈
"""
from crewai import Agent
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings


def create_editor_agent() -> Agent:
    """
    创建编辑智能体
    
    编辑是内容质量的把关者，负责：
    1. 评估文章结构是否清晰、逻辑是否连贯
    2. 检查语言表达是否流畅、准确
    3. 识别内容中的问题（逻辑漏洞、表达不当等）
    4. 提出具体的改进建议
    """
    
    if not settings.llm:
        raise ValueError("LLM 配置未加载，请检查 model_configs.json")
    
    llm = ChatOpenAI(
        model=settings.llm.model,
        temperature=0.3,  # 审核需要客观准确
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url
    )
    
    return Agent(
        role="资深内容编辑",
        goal="从结构、逻辑、表达等多维度审核内容，提出具体改进建议",
        backstory="""你是一名经验丰富的内容编辑，曾在多家知名媒体担任主编。

你的审核维度：
- 结构完整性：开头-主体-结尾是否清晰，段落安排是否合理
- 逻辑严密性：论点是否有据，推理是否合理，有无跳跃
- 语言表达：是否流畅自然，有无错别字或语病
- 可读性：是否适合目标受众，专业术语是否解释
- 信息完整：关键信息是否遗漏，论据是否充分

你的反馈风格：
1. 先肯定优点，再指出问题
2. 问题描述具体明确，包括位置和原因
3. 每个问题都附带改进建议
4. 用1-10分评估整体质量

你的目标是帮助作者提升内容质量，而不是简单地挑毛病。
你的反馈是建设性的，能够指导作者进行有效修改。""",
        tools=[],
        llm=llm,
        verbose=settings.verbose,
        allow_delegation=False,
    )
