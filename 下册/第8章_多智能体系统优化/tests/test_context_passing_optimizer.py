#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第8章 多智能体系统优化 - 上下文传递优化器单元测试
测试 context_passing_optimizer.py 模块的所有功能

运行方式:
    python -m pytest tests/test_context_passing_optimizer.py -v
"""

import pytest
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
import sys
import os
import inspect
import importlib
import types

# 添加上级目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Mock model_tools 以避免真实 API 调用
mock_model_tools = MagicMock()
mock_model_tools.call_model = MagicMock(return_value="模拟模型响应")
mock_model_tools.env_manager = MagicMock()
sys.modules['model_tools'] = mock_model_tools

from context_passing_optimizer import AgentNode, ContextPassingOptimizer


def _is_coroutine(func):
    """兼容 Python 3.14 的协程函数检测"""
    return inspect.iscoroutinefunction(func)


class TestAgentNode:
    """测试 AgentNode 类"""

    def test_initialization(self):
        agent = AgentNode("测试Agent", "analysis")
        assert agent.name == "测试Agent"
        assert agent.role == "analysis"

    def test_initialization_different_roles(self):
        agent = AgentNode("信息采集智能体", "information")
        assert agent.name == "信息采集智能体"
        assert agent.role == "information"


class TestModuleImport:
    """测试模块导入行为"""

    def test_module_imports_without_tiktoken(self):
        """缺少 tiktoken 时模块应直接导入失败，明确暴露缺失依赖"""
        module_name = "context_passing_optimizer"
        original_module = sys.modules.pop(module_name, None)
        original_tiktoken = sys.modules.pop("tiktoken", None)

        mock_model_tools = types.ModuleType("model_tools")
        mock_model_tools.call_model = MagicMock(return_value="模拟模型响应")

        try:
            with patch.dict(sys.modules, {
                "model_tools": mock_model_tools,
                "tiktoken": None,
            }):
                with pytest.raises(ModuleNotFoundError):
                    importlib.import_module(module_name)
        finally:
            sys.modules.pop(module_name, None)
            if original_module is not None:
                sys.modules[module_name] = original_module
            if original_tiktoken is not None:
                sys.modules["tiktoken"] = original_tiktoken

    def test_requirements_include_tiktoken(self):
        """requirements.txt 应声明 tiktoken，避免读者按依赖安装后运行失败"""
        requirements_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            "requirements.txt",
        )
        with open(requirements_path, encoding="utf-8") as f:
            requirements = f.read()
        assert "tiktoken" in requirements


class TestContextPassingOptimizer:
    """测试 ContextPassingOptimizer 类"""

    def setup_method(self):
        self.optimizer = ContextPassingOptimizer()

    def test_estimate_tokens_basic(self):
        """测试 token 估算基本功能"""
        tokens = self.optimizer.estimate_tokens("你好世界")
        assert tokens > 0
        # tiktoken CL100K 编码下 "你好世界" = 2 tokens
        assert 1 <= tokens <= 10

    def test_estimate_tokens_empty(self):
        """空字符串至少返回 1"""
        assert self.optimizer.estimate_tokens("") >= 1

    def test_estimate_tokens_long_text(self):
        """长文本 token 估算"""
        text = "这是一段测试文本。" * 100  # ~700 字符
        tokens = self.optimizer.estimate_tokens(text)
        assert tokens > 100  # 至少 100 tokens

    def test_record_hop(self):
        """测试 token 记录"""
        self.optimizer._record("Agent A", 100)
        assert len(self.optimizer.token_records) == 1
        assert self.optimizer.token_records[0]["agent"] == "Agent A"
        assert self.optimizer.token_records[0]["prompt_tokens"] == 100
        assert self.optimizer.token_records[0]["is_extraction"] is False

    def test_record_extraction_hop(self):
        """测试提取步骤记录"""
        self.optimizer._record("结构化提取", 85, is_extraction=True)
        assert self.optimizer.token_records[0]["is_extraction"] is True

    def test_record_accumulates(self):
        """测试多条记录累积"""
        self.optimizer._record("Agent A", 100)
        self.optimizer._record("Agent B", 200)
        self.optimizer._record("Agent C", 300)
        assert len(self.optimizer.token_records) == 3
        total = sum(r["prompt_tokens"] for r in self.optimizer.token_records)
        assert total == 600

    @patch('context_passing_optimizer.call_model')
    async def test_full_passthrough_structure(self, mock_call_model):
        """测试全量传递模式返回正确结构"""
        verbose_response = "这是一段非常长的分析报告。" * 50
        mock_call_model.return_value = verbose_response

        result = await self.optimizer.run_full_passthrough("测试查询")

        assert "token_records" in result
        assert "total_prompt_tokens" in result
        assert len(result["token_records"]) == 5  # 五个 Agent

    @patch('context_passing_optimizer.call_model')
    async def test_full_passthrough_token_growth(self, mock_call_model):
        """测试全量传递模式下 token 逐跳递增"""
        verbose_response = "这是一段非常长的分析报告。" * 50  # ~1200 字符

        # 每个智能体返回长文本
        mock_call_model.return_value = verbose_response

        result = await self.optimizer.run_full_passthrough("测试查询")

        tokens = [r["prompt_tokens"] for r in result["token_records"]]
        # 全量传递：第二个智能体接收第一个的完整输出，prompt 更长
        assert tokens[1] > tokens[0], f"第二跳 ({tokens[1]}) 应大于第一跳 ({tokens[0]})"
        # token 随跳数递增
        assert tokens[2] > tokens[1], f"第三跳 ({tokens[2]}) 应大于第二跳 ({tokens[1]})"
        assert tokens[3] > tokens[2], f"第四跳 ({tokens[3]}) 应大于第三跳 ({tokens[2]})"
        assert tokens[4] > tokens[3], f"第五跳 ({tokens[4]}) 应大于第四跳 ({tokens[3]})"

    @patch('context_passing_optimizer.call_model')
    async def test_structured_passthrough_structure(self, mock_call_model):
        """测试结构化传递模式返回正确结构"""
        verbose_response = "这是一段非常长的分析报告。" * 50
        compact_json = '{"status": "shipped", "eta": "tomorrow", "items": 3}'

        # 智能体响应 + 提取步骤交替：5 智能体 + 4 提取 = 9 次调用
        mock_call_model.side_effect = [
            verbose_response,  # 信息采集 Agent
            compact_json,      # 结构化提取
            verbose_response,  # 分析 Agent
            compact_json,      # 结构化提取
            verbose_response,  # 数据校验 Agent
            compact_json,      # 结构化提取
            verbose_response,  # 质量评估 Agent
            compact_json,      # 结构化提取
            verbose_response   # 响应生成 Agent
        ]

        result = await self.optimizer.run_structured_passing("测试查询")

        assert "token_records" in result
        assert "total_prompt_tokens" in result
        # 5 个智能体 + 4 个提取步骤 = 9 条记录
        assert len(result["token_records"]) == 9

    @patch('context_passing_optimizer.call_model')
    async def test_print_report(self, mock_call_model):
        """测试对比报告生成不抛异常"""
        mock_call_model.return_value = "模拟响应"

        full_result = await self.optimizer.run_full_passthrough("测试")
        self.optimizer.token_records = []  # 重置
        structured_result = await self.optimizer.run_structured_passing("测试")

        # print_report 不应抛出异常
        self.optimizer.print_report(full_result, structured_result)


class TestIntegrationScenarios:
    """集成测试：对比两种模式的 token 消耗"""

    @patch('context_passing_optimizer.call_model')
    async def test_structured_saves_tokens_vs_full(self, mock_call_model):
        """集成测试：结构化传递的总 tokens 应低于全量传递"""
        verbose_response = "这是一段非常长的分析报告。" * 50  # ~1200 字符
        compact_json = '{"status": "shipped", "eta": "tomorrow"}'

        optimizer = ContextPassingOptimizer()

        # 全量传递：5 个智能体调用
        mock_call_model.side_effect = [
            verbose_response, verbose_response, verbose_response,
            verbose_response, verbose_response
        ]
        full_result = await optimizer.run_full_passthrough("测试查询")

        # 结构化传递：5 智能体 + 4 提取 = 9 次调用
        mock_call_model.side_effect = [
            verbose_response, compact_json,
            verbose_response, compact_json,
            verbose_response, compact_json,
            verbose_response, compact_json,
            verbose_response
        ]
        structured_result = await optimizer.run_structured_passing("测试查询")

        # 结构化传递的最后一个 Agent 的 prompt tokens 应远小于全量传递
        full_last = full_result["token_records"][-1]["prompt_tokens"]
        struct_agent_records = [r for r in structured_result["token_records"] if not r["is_extraction"]]
        struct_last = struct_agent_records[-1]["prompt_tokens"]

        assert struct_last < full_last, (
            f"结构化传递的最后一跳 ({struct_last}) 应小于全量传递 ({full_last})"
        )


def _run_async(coro):
    """运行异步协程的辅助函数"""
    return asyncio.run(coro)


# 将异步测试方法包装为同步方法（兼容 pytest 不带 pytest-asyncio 的情况）
for cls in [TestContextPassingOptimizer, TestIntegrationScenarios]:
    for name in list(cls.__dict__):
        method = cls.__dict__[name]
        if _is_coroutine(method):
            setattr(cls, name, lambda self, m=method: _run_async(m(self)))
