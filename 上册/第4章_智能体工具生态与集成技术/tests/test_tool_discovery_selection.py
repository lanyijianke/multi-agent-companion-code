#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第4章 智能体工具生态与集成技术 - 工具发现与选择测试

本测试文件对tool_discovery_selection_demo.py中的核心功能进行单元测试。
测试覆盖工具定义、分层发现、关键词发现、上下文感知选择等关键功能。
"""

import pytest
import sys
import os
from unittest.mock import patch

# 添加父目录到Python路径，以便导入示例模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 添加model_tools路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), 'model_tools'))

# 导入测试模块
from tool_discovery_selection_demo import (
    Tool, HierarchicalToolDiscovery, KeywordBasedToolDiscovery, ContextAwareToolSelector
)


class TestTool:
    """测试工具数据结构"""

    def test_tool_creation(self):
        """测试Tool的创建"""
        tool = Tool(
            name="text_analyzer",
            description="分析文本内容和情感",
            category="text_processing",
            tags=["nlp", "sentiment", "analysis"],
            parameters={
                "text": {"type": "string", "description": "待分析的文本"},
                "language": {"type": "string", "default": "zh"}
            },
            usage_examples=[
                "分析这段文本的情感倾向",
                "提取文本中的关键词"
            ]
        )

        assert tool.name == "text_analyzer"
        assert tool.description == "分析文本内容和情感"
        assert tool.category == "text_processing"
        assert "nlp" in tool.tags
        assert "text" in tool.parameters
        assert len(tool.usage_examples) == 2

    def test_tool_to_dict(self):
        """测试Tool转字典"""
        tool = Tool(
            name="calculator",
            description="数学计算器",
            category="math"
        )

        data = tool.to_dict()

        assert isinstance(data, dict)
        assert data["name"] == "calculator"
        assert data["description"] == "数学计算器"
        assert data["category"] == "math"

    def test_tool_from_dict(self):
        """测试从字典创建Tool"""
        data = {
            "name": "translator",
            "description": "文本翻译工具",
            "category": "translation",
            "tags": ["nlp", "translation"],
            "parameters": {"text": {"type": "string"}},
            "usage_examples": ["翻译英文到中文"]
        }

        tool = Tool.from_dict(data)

        assert isinstance(tool, Tool)
        assert tool.name == "translator"
        assert tool.category == "translation"
        assert "nlp" in tool.tags

    def test_tool_matches_query(self):
        """测试工具与查询的匹配"""
        tool = Tool(
            name="weather_api",
            description="获取天气信息",
            category="api",
            tags=["weather", "forecast"]
        )

        # 应该匹配的查询
        assert tool.matches_query("天气")
        assert tool.matches_query("forecast")
        assert tool.matches_query("天气预报")

        # 不应该匹配的查询
        assert not tool.matches_query("股票")
        assert not tool.matches_query("烹饪")


class TestHierarchicalToolDiscovery:
    """测试分层工具发现"""

    def setup_method(self):
        """测试前设置"""
        self.discovery = HierarchicalToolDiscovery()

        # 添加一些测试工具
        self.sample_tools = [
            Tool("text_analyzer", "文本分析", "nlp", ["text", "analysis"]),
            Tool("calculator", "计算器", "math", ["math", "calculation"]),
            Tool("translator", "翻译", "translation", ["translate", "language"]),
            Tool("weather_api", "天气API", "api", ["weather", "forecast"])
        ]

        for tool in self.sample_tools:
            self.discovery.add_tool(tool)

    def test_init(self):
        """测试HierarchicalToolDiscovery初始化"""
        # Create a fresh instance to verify initial state, ignoring setup_method
        discovery = HierarchicalToolDiscovery()
        assert isinstance(discovery.tools, dict)
        assert isinstance(discovery.categories, dict)
        assert len(discovery.tools) == 0  # 初始为空

    def test_add_tool(self):
        """测试添加工具"""
        tool = Tool("test_tool", "测试工具", "test", ["testing"])

        initial_count = len(self.discovery.tools)
        self.discovery.add_tool(tool)

        assert len(self.discovery.tools) == initial_count + 1
        assert tool.name in self.discovery.tools
        assert self.discovery.tools[tool.name] == tool

        # 验证分类索引
        assert "test" in self.discovery.categories
        assert tool.name in self.discovery.categories["test"]

    def test_discover_by_category(self):
        """测试按类别发现工具"""
        tools = self.discovery.discover_by_category("nlp")

        assert isinstance(tools, list)
        assert len(tools) == 1
        assert tools[0].name == "text_analyzer"

    def test_discover_by_tags(self):
        """测试按标签发现工具"""
        tools = self.discovery.discover_by_tags(["math"])

        assert isinstance(tools, list)
        assert len(tools) == 1
        assert tools[0].name == "calculator"

    def test_discover_by_complexity(self):
        """测试按复杂度发现工具"""
        # 设置复杂度
        self.discovery.tools["text_analyzer"].complexity = "high"
        self.discovery.tools["calculator"].complexity = "low"

        high_complexity = self.discovery.discover_by_complexity("high")
        low_complexity = self.discovery.discover_by_complexity("low")

        assert len(high_complexity) == 1
        assert len(low_complexity) == 1
        assert high_complexity[0].name == "text_analyzer"
        assert low_complexity[0].name == "calculator"

    def test_hierarchical_search(self):
        """测试分层搜索"""
        query = "文本分析"

        results = self.discovery.hierarchical_search(query)

        assert isinstance(results, dict)
        assert "exact_matches" in results
        assert "category_matches" in results
        assert "tag_matches" in results
        assert "related_matches" in results

    def test_get_category_hierarchy(self):
        """测试获取类别层次结构"""
        hierarchy = self.discovery.get_category_hierarchy()

        assert isinstance(hierarchy, dict)
        # 应该包含已添加工具的类别
        assert "nlp" in hierarchy
        assert "math" in hierarchy

    def test_get_tool_stats(self):
        """测试工具统计"""
        stats = self.discovery.get_tool_stats()

        assert isinstance(stats, dict)
        assert "total_tools" in stats
        assert "categories" in stats
        assert stats["total_tools"] == 4  # 我们添加了4个工具


class TestKeywordBasedToolDiscovery:
    """测试关键词工具发现"""

    def setup_method(self):
        """测试前设置"""
        self.discovery = KeywordBasedToolDiscovery()

        # 添加测试工具
        tools = [
            Tool("sentiment_analyzer", "情感分析工具，分析文本情感", "nlp", ["sentiment", "emotion"]),
            Tool("keyword_extractor", "关键词提取工具", "nlp", ["keyword", "extraction"]),
            Tool("calculator", "数学计算器", "math", ["calculate", "math"])
        ]

        for tool in tools:
            self.discovery.add_tool(tool)

    def test_init(self):
        """测试KeywordBasedToolDiscovery初始化"""
        assert isinstance(self.discovery.keyword_index, dict)
        assert isinstance(self.discovery.tools, dict)

    def test_build_keyword_index(self):
        """测试关键词索引构建"""
        tool = Tool("test_tool", "这是一个测试工具", "test", ["test", "demo"])

        self.discovery.add_tool(tool)

        # 验证关键词索引
        assert "测试" in self.discovery.keyword_index
        assert "工具" in self.discovery.keyword_index
        assert tool.name in self.discovery.keyword_index["测试"]

    def test_search_by_keywords(self):
        """测试关键词搜索"""
        results = self.discovery.search_by_keywords("情感")

        assert isinstance(results, list)
        assert len(results) >= 1
        assert any("sentiment_analyzer" == tool.name for tool in results)

    def test_search_by_multiple_keywords(self):
        """测试多关键词搜索"""
        results = self.discovery.search_by_keywords("关键词 提取")

        assert isinstance(results, list)
        assert len(results) >= 1

    def test_rank_by_relevance(self):
        """测试相关性排序"""
        query = "情感分析"
        results = self.discovery.search_by_keywords(query)

        # 验证结果按相关性排序
        if len(results) > 1:
            # 第一个结果的相关性应该最高
            assert results[0].name == "sentiment_analyzer"

    def test_get_popular_keywords(self):
        """测试热门关键词获取"""
        keywords = self.discovery.get_popular_keywords()

        assert isinstance(keywords, list)
        # 应该包含一些关键词
        assert len(keywords) > 0


class TestContextAwareToolSelector:
    """测试上下文感知工具选择器"""

    def setup_method(self):
        """测试前设置"""
        self.selector = ContextAwareToolSelector()

        # 添加测试工具
        tools = [
            Tool("text_analyzer", "文本分析工具", "nlp", ["text", "analysis"],
                 usage_context=["文档处理", "内容分析"]),
            Tool("calculator", "计算器", "math", ["math", "calculation"],
                 usage_context=["数学计算", "数据处理"]),
            Tool("weather_api", "天气API", "api", ["weather", "forecast"],
                 usage_context=["天气查询", "出行规划"])
        ]

        for tool in tools:
            self.selector.add_tool(tool)

    def test_init(self):
        """测试ContextAwareToolSelector初始化"""
        assert isinstance(self.selector.context_patterns, dict)
        assert isinstance(self.selector.tool_history, dict)

    def test_analyze_context(self):
        """测试上下文分析"""
        user_input = "请分析这段文本的情感倾向"

        context = self.selector.analyze_context(user_input)

        assert isinstance(context, dict)
        assert "intent" in context
        assert "entities" in context
        assert "keywords" in context

    def test_select_tools_by_context(self):
        """测试基于上下文的工具选择"""
        context = {
            "intent": "analyze",
            "keywords": ["文本", "分析"],
            "task_type": "sentiment_analysis"
        }

        tools = self.selector.select_tools_by_context(context, max_tools=2)

        assert isinstance(tools, list)
        assert len(tools) <= 2

    def test_rank_tools_by_context_fit(self):
        """测试工具按上下文匹配度排序"""
        context = {
            "intent": "calculate",
            "keywords": ["数学", "计算"]
        }

        tools = self.selector.rank_tools_by_context_fit(context)

        assert isinstance(tools, list)
        if len(tools) > 1:
            # 计算器应该排在前面
            assert tools[0].name == "calculator"

    def test_adapt_to_user_behavior(self):
        """测试用户行为适应"""
        user_id = "user_123"
        tool_name = "text_analyzer"

        # 记录工具使用
        self.selector.record_tool_usage(user_id, tool_name)

        # 验证历史记录
        assert user_id in self.selector.tool_history
        assert tool_name in self.selector.tool_history[user_id]

    def test_personalize_recommendations(self):
        """测试个性化推荐"""
        user_id = "user_456"

        # 添加一些使用历史
        self.selector.record_tool_usage(user_id, "text_analyzer")
        self.selector.record_tool_usage(user_id, "text_analyzer")
        self.selector.record_tool_usage(user_id, "calculator")

        recommendations = self.selector.personalize_recommendations(user_id)

        assert isinstance(recommendations, list)
        # text_analyzer 应该排在前面（使用次数更多）
        if len(recommendations) > 1:
            assert recommendations[0].name == "text_analyzer"

    @patch('tool_discovery_selection_demo.call_model')
    def test_intelligent_context_analysis(self, mock_call_model):
        """测试智能上下文分析"""
        mock_call_model.return_value = '{"intent": "analyze", "confidence": 0.85, "task_type": "sentiment_analysis"}'

        user_input = "分析这段文字的情感"

        result = self.selector.intelligent_context_analysis(user_input)

        assert isinstance(result, dict)
        assert "intent" in result
        assert "confidence" in result


class TestIntegration:
    """集成测试"""

    def test_full_tool_discovery_workflow(self):
        """测试完整工具发现工作流"""
        # 创建分层发现器
        hierarchical = HierarchicalToolDiscovery()

        # 添加工具
        tools = [
            Tool("sentiment_analyzer", "情感分析", "nlp", ["sentiment", "text"]),
            Tool("calculator", "计算器", "math", ["math", "calculate"]),
            Tool("translator", "翻译工具", "translation", ["translate", "language"])
        ]

        for tool in tools:
            hierarchical.add_tool(tool)

        # 测试分层搜索
        results = hierarchical.hierarchical_search("情感分析")

        assert isinstance(results, dict)
        assert "exact_matches" in results

        # 应该找到情感分析工具
        all_matches = (results.get("exact_matches", []) +
                      results.get("category_matches", []) +
                      results.get("tag_matches", []) +
                      results.get("related_matches", []))

        assert len(all_matches) > 0
        tool_names = [tool.name for tool in all_matches]
        assert "sentiment_analyzer" in tool_names

    def test_context_aware_selection_workflow(self):
        """测试上下文感知选择工作流"""
        selector = ContextAwareToolSelector()

        # 添加工具
        tools = [
            Tool("text_processor", "文本处理", "nlp", ["text"],
                 usage_context=["文档处理", "文本分析"]),
            Tool("data_analyzer", "数据分析", "analytics", ["data", "analysis"],
                 usage_context=["数据处理", "统计分析"])
        ]

        for tool in tools:
            selector.add_tool(tool)

        # 分析用户输入
        user_input = "请帮我分析这份文档的内容"

        # 选择工具
        context = selector.analyze_context(user_input)
        selected_tools = selector.select_tools_by_context(context)

        assert isinstance(selected_tools, list)
        assert len(selected_tools) > 0

    def test_keyword_and_context_integration(self):
        """测试关键词发现和上下文选择的集成"""
        # 创建关键词发现器
        keyword_discovery = KeywordBasedToolDiscovery()
        context_selector = ContextAwareToolSelector()

        # 添加相同工具到两个系统
        tool = Tool("comprehensive_analyzer", "综合分析工具，支持文本和数据分析",
                   "analytics", ["text", "data", "analysis"])

        keyword_discovery.add_tool(tool)
        context_selector.add_tool(tool)

        query = "分析这份数据和文本"

        # 用关键词发现器搜索
        keyword_results = keyword_discovery.search_by_keywords(query)

        # 用上下文选择器分析和选择
        context = context_selector.analyze_context(query)
        context_results = context_selector.select_tools_by_context(context)

        # 两个方法都应该找到工具
        assert len(keyword_results) > 0
        assert len(context_results) > 0
        assert keyword_results[0].name == context_results[0].name == "comprehensive_analyzer"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])