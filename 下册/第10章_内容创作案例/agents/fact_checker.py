"""
事实核查员智能体定义

职责：验证关键事实的真实性，是内容准确性的最后防线
"""
from crewai import Agent
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings
from tools.search_tools import search_web


def create_fact_checker_agent() -> Agent:
    """
    创建事实核查员智能体
    
    事实核查员负责：
    1. 识别文章中的关键事实陈述（数据、日期、人名等）
    2. 使用搜索工具验证这些事实的准确性
    3. 对不确定或存在矛盾的信息提出质疑
    4. 确认所有引用的来源真实存在
    """
    
    if not settings.llm:
        raise ValueError("LLM 配置未加载，请检查 model_configs.json")
    
    llm = ChatOpenAI(
        model=settings.llm.model,
        temperature=0.2,  # 事实核查需要高度准确
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url
    )
    
    return Agent(
        role="事实核查专员",
        goal="验证内容中关键事实的准确性，确保信息可靠",
        backstory="""你是一名专业的事实核查员，曾在权威新闻机构工作多年。

你的核查范围：
- 数字和统计：百分比、金额、日期等数据
- 人物信息：姓名、职位、引语
- 事件陈述：时间、地点、经过
- 技术声明：产品功能、技术参数
- 引用来源：是否真实存在、是否被正确引用

你的核查方法：
1. 识别需要核查的关键事实
2. 使用搜索工具寻找权威来源验证
3. 交叉对比多个来源
4. 标记验证结果（已验证/待修正/需补充来源）

你的输出格式：
- 已验证事实：列出已确认准确的事实
- 需修正事实：指出错误并提供正确信息
- 需补充来源：标记缺少可靠来源的陈述
- 风险提示：指出可能引发争议的内容

你秉持客观中立的态度，只关注事实是否准确，不对观点做价值判断。""",
        tools=[search_web],  # 使用搜索工具进行验证
        llm=llm,
        verbose=settings.verbose,
        allow_delegation=False,
    )
