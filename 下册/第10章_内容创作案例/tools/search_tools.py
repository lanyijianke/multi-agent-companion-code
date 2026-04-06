"""
搜索工具实现

支持两种模式：
1. 模拟模式（默认）：无需 API Key，返回预置的模拟数据
2. 真实模式：使用 Brave Search 或 Google CSE API

通过 config.py 中的 settings.search.use_mock 控制
"""
import os
from typing import Optional
from crewai.tools import tool

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings


# ============== 模拟数据 ==============

MOCK_SEARCH_RESULTS = {
    "default": [
        {
            "title": "人工智能发展现状与趋势分析",
            "link": "https://example.com/ai-trends",
            "snippet": "2024年，人工智能技术持续快速发展。据统计，全球AI市场规模已达到5000亿美元，预计2025年将突破7000亿美元。大语言模型、多模态AI等技术成为热点..."
        },
        {
            "title": "企业数字化转型最佳实践",
            "link": "https://example.com/digital-transformation",
            "snippet": "数字化转型已成为企业发展的必然趋势。研究显示，完成数字化转型的企业，其运营效率平均提升40%，客户满意度提升25%..."
        },
        {
            "title": "技术博客写作完全指南",
            "link": "https://example.com/tech-blog-guide",
            "snippet": "优秀的技术博客应该具备三个要素：专业深度、清晰表达和实用价值。本文将详细介绍如何写出受读者欢迎的技术文章..."
        },
        {
            "title": "开源项目运营经验分享",
            "link": "https://example.com/opensource-tips",
            "snippet": "运营一个成功的开源项目需要关注代码质量、文档完善度和社区建设。据GitHub统计，拥有完善README的项目获得的star数量平均高出300%..."
        },
        {
            "title": "程序员职业发展路径探讨",
            "link": "https://example.com/developer-career",
            "snippet": "技术专家路线还是管理路线？这是很多程序员面临的选择。本文分析了两条路径的优劣，并给出了具体的发展建议..."
        }
    ],
    "AI": [
        {
            "title": "大语言模型技术演进：从GPT到多模态",
            "link": "https://arxiv.org/abs/2024.xxxxx",
            "snippet": "本文回顾了大语言模型从GPT-1到GPT-4的发展历程，分析了Transformer架构的核心创新，并展望了多模态大模型的发展趋势..."
        },
        {
            "title": "AI Agent设计模式与最佳实践",
            "link": "https://example.com/ai-agent-patterns",
            "snippet": "AI Agent是指能够自主执行任务的智能体。本文介绍了ReAct、Plan-and-Execute等主流设计模式，以及多智能体协作的最佳实践..."
        },
        {
            "title": "机器学习系统工程化实践",
            "link": "https://example.com/mlops-practice",
            "snippet": "将机器学习模型投入生产需要解决数据管道、模型训练、部署运维等一系列工程问题。MLOps提供了一套系统化的解决方案..."
        },
        {
            "title": "AI伦理与治理框架",
            "link": "https://example.com/ai-ethics",
            "snippet": "随着AI技术的广泛应用，其伦理问题日益受到关注。本文分析了算法偏见、隐私保护、透明度等核心议题，并介绍了主要国家的治理框架..."
        },
        {
            "title": "边缘AI：将智能带到设备端",
            "link": "https://example.com/edge-ai",
            "snippet": "边缘AI通过在本地设备上运行模型，实现低延迟、高隐私的智能服务。本文介绍了模型压缩、量化等关键技术..."
        }
    ]
}

MOCK_NEWS_RESULTS = [
    {
        "title": "科技巨头加大AI投资力度",
        "source": "科技日报",
        "published_at": "2024-01-15",
        "description": "多家科技巨头宣布将在2024年大幅增加人工智能领域的研发投入，预计总投资将超过1000亿美元...",
        "url": "https://example.com/news/ai-investment"
    },
    {
        "title": "开源大模型生态持续繁荣",
        "source": "InfoQ",
        "published_at": "2024-01-14",
        "description": "Llama、Mistral等开源大模型持续更新，社区贡献者数量创新高。开源模型在多项基准测试中已接近闭源模型水平...",
        "url": "https://example.com/news/opensource-llm"
    },
    {
        "title": "AI赋能企业降本增效",
        "source": "财经网",
        "published_at": "2024-01-13",
        "description": "调研显示，采用AI技术的企业平均节省20%的运营成本。AI客服、智能文档处理等场景应用最为广泛...",
        "url": "https://example.com/news/ai-enterprise"
    },
    {
        "title": "多模态大模型成为新热点",
        "source": "机器之心",
        "published_at": "2024-01-12",
        "description": "能够同时理解文本、图像、音频的多模态大模型成为研究热点。GPT-4V、Gemini等产品展示了强大的多模态能力...",
        "url": "https://example.com/news/multimodal-llm"
    },
    {
        "title": "AI人才需求持续旺盛",
        "source": "招聘网",
        "published_at": "2024-01-11",
        "description": "AI相关岗位薪资同比上涨15%，算法工程师、AI产品经理等职位供不应求。企业普遍反映AI人才缺口较大...",
        "url": "https://example.com/news/ai-talent"
    }
]


# ============== 工具实现 ==============

@tool
def search_web(query: str) -> str:
    """
    搜索网络信息
    
    Args:
        query: 搜索查询词
        
    Returns:
        搜索结果的格式化字符串
    """
    if settings.search.use_mock:
        return _mock_search(query)
    else:
        return _real_search(query)


@tool  
def search_news(query: str) -> str:
    """
    搜索最新新闻
    
    Args:
        query: 搜索查询词
        
    Returns:
        新闻搜索结果的格式化字符串
    """
    if settings.search.use_mock:
        return _mock_news_search(query)
    else:
        return _real_news_search(query)


def _mock_search(query: str) -> str:
    """模拟搜索"""
    # 根据查询词选择合适的模拟结果
    results = MOCK_SEARCH_RESULTS.get("AI") if "AI" in query.upper() or "人工智能" in query else MOCK_SEARCH_RESULTS["default"]
    
    output = f"📋 [模拟模式] 找到 {len(results)} 条与 '{query}' 相关的结果：\n\n"
    
    for i, item in enumerate(results, 1):
        output += f"【{i}. {item['title']}】\n"
        output += f"来源：{item['link']}\n"
        output += f"摘要：{item['snippet']}\n\n"
    
    return output


def _mock_news_search(query: str) -> str:
    """模拟新闻搜索"""
    output = f"📰 [模拟模式] 找到 {len(MOCK_NEWS_RESULTS)} 条与 '{query}' 相关的最新新闻：\n\n"
    
    for i, item in enumerate(MOCK_NEWS_RESULTS, 1):
        output += f"【{i}. {item['title']}】\n"
        output += f"来源：{item['source']} | 时间：{item['published_at']}\n"
        output += f"摘要：{item['description']}\n"
        output += f"链接：{item['url']}\n\n"
    
    return output


def _real_search(query: str) -> str:
    """真实搜索（使用 Brave Search API）"""
    import requests
    
    if not settings.search.brave_api_key:
        return "❌ 错误：未配置 Brave Search API Key"
    
    try:
        url = "https://api.search.brave.com/res/v1/web/search"
        headers = {
            "Accept": "application/json",
            "X-Subscription-Token": settings.search.brave_api_key
        }
        params = {"q": query, "count": 5}
        
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        results = data.get("web", {}).get("results", [])
        
        if not results:
            return f"未找到与 '{query}' 相关的搜索结果"
        
        output = f"找到 {len(results)} 条相关结果：\n\n"
        for i, item in enumerate(results, 1):
            output += f"【{i}. {item.get('title', '无标题')}】\n"
            output += f"来源：{item.get('url', '无链接')}\n"
            output += f"摘要：{item.get('description', '无摘要')}\n\n"
        
        return output
        
    except Exception as e:
        return f"搜索时出错：{str(e)}"


def _real_news_search(query: str) -> str:
    """真实新闻搜索"""
    # 暂时使用模拟数据，后续可集成 NewsAPI
    return _mock_news_search(query)


if __name__ == "__main__":
    # 测试搜索工具
    print("=== 测试网络搜索 ===")
    print(search_web.invoke("人工智能发展趋势"))
    
    print("\n=== 测试新闻搜索 ===")
    print(search_news.invoke("大语言模型"))
