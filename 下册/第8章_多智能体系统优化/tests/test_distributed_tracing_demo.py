#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
distributed_tracing_demo.py 的单元测试

测试策略：
- 在导入模块前 mock 掉 phoenix.otel.register，避免对 Phoenix 服务器的依赖
- 使用 mock OTel tracer 测试核心业务逻辑
- 测试覆盖：初始化、process() 返回值、_call_llm span 属性、模块导入
"""

import json
import sys
import os
from unittest.mock import MagicMock, patch

import pytest

# 添加上级目录到 Python 路径，让 pytest 能找到被测模块
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ---------- 模块导入测试 ----------

class TestModuleImport:
    """验证模块可以被正常导入"""

    def test_module_imports_without_error(self):
        """模块应能正常导入（mock 掉 Phoenix 后不应抛出 ImportError）"""
        # mock phoenix.otel.register 使其返回一个假的 tracer provider
        mock_tracer = MagicMock()
        mock_provider = MagicMock()
        mock_provider.get_tracer.return_value = mock_tracer

        with patch.dict("sys.modules", {"phoenix": MagicMock(), "phoenix.otel": MagicMock()}):
            # 重新导入以获取 mock 后的模块
            import importlib
            if "distributed_tracing_demo" in sys.modules:
                importlib.reload(sys.modules["distributed_tracing_demo"])
            else:
                import distributed_tracing_demo  # noqa: F401
            assert True  # 如果没有抛异常就通过


# ---------- Fixtures ----------

# 在 session 级别做一次性的模块导入 mock
@pytest.fixture(scope="session")
def mock_phoenix_modules():
    """预创建 phoenix 相关的 mock 模块，注入 sys.modules"""
    mock_phoenix = MagicMock()
    mock_phoenix_otel = MagicMock()
    # register 返回一个 tracer provider
    mock_provider = MagicMock()
    mock_tracer = MagicMock()
    mock_provider.get_tracer.return_value = mock_tracer
    mock_phoenix_otel.register.return_value = mock_provider
    mock_phoenix.otel = mock_phoenix_otel

    # 关键：让 tracer.tool 作为装饰器使用时透传原始函数
    # 真实的 @tracer.tool 会包装函数使其成为 TOOL span，
    # 在测试中我们只需要它原样返回函数即可
    mock_tracer.tool = lambda **_kwargs: (lambda fn: fn)

    return mock_phoenix, mock_phoenix_otel, mock_provider, mock_tracer


@pytest.fixture(scope="session")
def dtm(mock_phoenix_modules):
    """导入被测模块并返回模块对象"""
    import importlib

    mock_phoenix, _, _, _ = mock_phoenix_modules

    # 构造一个 mock model_tools，使 HAS_MODEL_TOOLS=True，
    # 然后在测试中 patch call_model 来避免真实 API 调用。
    import types
    mock_model_tools = types.ModuleType("model_tools")
    mock_model_tools.call_model = MagicMock(return_value="测试模型响应")
    mock_model_tools.env_manager = MagicMock()
    mock_model_tools.env_manager.get_model_config.return_value = {"model": "test-model"}

    # 清除可能残留的缓存导入（包括 model_tools 及其子模块）
    for mod_name in list(sys.modules.keys()):
        if "distributed_tracing_demo" in mod_name or "model_tools" in mod_name:
            del sys.modules[mod_name]

    with patch.dict("sys.modules", {
        "phoenix": mock_phoenix,
        "phoenix.otel": mock_phoenix.otel,
        "model_tools": mock_model_tools,
    }):
        import distributed_tracing_demo
        sys.modules["distributed_tracing_demo"] = distributed_tracing_demo
        return distributed_tracing_demo


@pytest.fixture()
def fresh_dtm(dtm):
    """每个测试用例获取一个"干净"的模块引用（不重载模块本身）"""
    return dtm


# ---------- TracedAgent 初始化测试 ----------

class TestTracedAgentInit:
    """测试 TracedAgent 基类的初始化"""

    def test_init_with_name_only(self, fresh_dtm):
        """只传 name 时，description 应为空字符串"""
        agent = fresh_dtm.TracedAgent("测试Agent")
        assert agent.name == "测试Agent"
        assert agent.description == ""

    def test_init_with_name_and_description(self, fresh_dtm):
        """同时传 name 和 description"""
        agent = fresh_dtm.TracedAgent("测试Agent", description="这是一个测试智能体")
        assert agent.name == "测试Agent"
        assert agent.description == "这是一个测试智能体"

    def test_init_name_stored_correctly(self, fresh_dtm):
        """name 属性应原样保存，不做任何处理"""
        agent = fresh_dtm.TracedAgent("Agent-A1_B2")
        assert agent.name == "Agent-A1_B2"


# ---------- TracedAgent.process() 测试 ----------

class TestTracedAgentProcess:
    """测试 TracedAgent.process() 的返回值和 span 行为"""

    def test_execute_raises_not_implemented(self, fresh_dtm):
        """直接调用基类的 _execute 应抛出 NotImplementedError"""
        agent = fresh_dtm.TracedAgent("测试")
        with pytest.raises(NotImplementedError):
            agent._execute("输入数据")

    def test_process_returns_string(self, fresh_dtm):
        """process() 应返回子类 _execute 的结果"""

        class DummyAgent(fresh_dtm.TracedAgent):
            def _execute(self, input_data: str) -> str:
                return f"处理结果: {input_data}"

        agent = DummyAgent("Dummy")
        result = agent.process("测试输入")
        assert isinstance(result, str)
        assert "测试输入" in result

    def test_process_calls_start_as_current_span(self, fresh_dtm):
        """process() 应通过 tracer 创建 span 并传入 openinference_span_kind='agent'"""

        class DummyAgent(fresh_dtm.TracedAgent):
            def _execute(self, input_data: str) -> str:
                return "done"

        agent = DummyAgent("SpanTest")
        tracer = fresh_dtm.tracer

        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            agent.process("输入")

            mock_span_ctx.assert_called_once()
            call_kwargs = mock_span_ctx.call_args[1]
            assert call_kwargs.get("openinference_span_kind") == "agent"
            assert call_kwargs.get("attributes", {}).get("agent.name") == "SpanTest"

    def test_process_sets_input_and_output(self, fresh_dtm):
        """process() 应调用 span.set_input 和 span.set_output"""

        class DummyAgent(fresh_dtm.TracedAgent):
            def _execute(self, input_data: str) -> str:
                return "处理完成"

        agent = DummyAgent("IO测试")
        tracer = fresh_dtm.tracer

        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            agent.process("我的输入")

            mock_span.set_input.assert_called_once_with("我的输入")
            mock_span.set_output.assert_called_once_with("处理完成")


# ---------- 子类测试 ----------

class TestReceptionAgent:
    """测试接待智能体"""

    def test_reception_agent_inherits_traced_agent(self, fresh_dtm):
        """ReceptionAgent 应继承 TracedAgent"""
        assert issubclass(fresh_dtm.ReceptionAgent, fresh_dtm.TracedAgent)

    def test_process_returns_expected_format(self, fresh_dtm):
        """ReceptionAgent.process() 返回值应包含大模型响应和任务分配信息"""
        agent = fresh_dtm.ReceptionAgent("接待智能体")
        tracer = fresh_dtm.tracer

        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            result = agent.process("用户想查订单")
            assert "需要查询订单、库存和物流" in result

    def test_process_creates_llm_span(self, fresh_dtm):
        """ReceptionAgent 应创建带有 OpenInference LLM 属性的 span"""
        agent = fresh_dtm.ReceptionAgent("接待智能体")
        tracer = fresh_dtm.tracer
        captured_spans = []

        def capture_span(*args, **kwargs):
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            captured_spans.append(mock_span)
            return mock_span

        with patch.object(tracer, "start_as_current_span", side_effect=capture_span):
            agent.process("测试意图")

        # 至少有两个 span：一个 AGENT span + 一个 LLM span
        assert len(captured_spans) >= 2

        # 验证存在 LLM 类型的 span
        llm_kind_found = False
        for mock_s in captured_spans:
            for c in mock_s.set_attribute.call_args_list:
                if c[0] == ("openinference.span.kind", "LLM"):
                    llm_kind_found = True
                    break
        assert llm_kind_found, "应存在一个 span 被标记为 LLM 类型"


class TestAnalysisAgent:
    """测试分析智能体"""

    def test_analysis_agent_inherits_traced_agent(self, fresh_dtm):
        """AnalysisAgent 应继承 TracedAgent"""
        assert issubclass(fresh_dtm.AnalysisAgent, fresh_dtm.TracedAgent)

    def test_process_returns_tool_results(self, fresh_dtm):
        """AnalysisAgent.process() 应汇总三个工具的调用结果"""
        agent = fresh_dtm.AnalysisAgent("分析智能体")
        tracer = fresh_dtm.tracer

        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            # mock 掉工具函数以避免真实 sleep
            with patch.object(fresh_dtm, "query_order", return_value={
                "order_id": "ORD-001", "status": "shipped", "amount": 199.0
            }), patch.object(fresh_dtm, "check_inventory", return_value={
                "product_id": "PRD-001", "stock": 50
            }), patch.object(fresh_dtm, "lookup_logistics", return_value={
                "order_id": "ORD-001", "carrier": "顺丰", "status": "已签收"
            }):
                result = agent.process("查询订单")

            assert "shipped" in result
            assert "50" in result
            assert "顺丰" in result


class TestExecutionAgent:
    """测试执行智能体"""

    def test_execution_agent_inherits_traced_agent(self, fresh_dtm):
        """ExecutionAgent 应继承 TracedAgent"""
        assert issubclass(fresh_dtm.ExecutionAgent, fresh_dtm.TracedAgent)

    def test_process_returns_completion_message(self, fresh_dtm):
        """ExecutionAgent.process() 应返回包含输入内容的完成消息"""
        agent = fresh_dtm.ExecutionAgent("执行智能体")
        tracer = fresh_dtm.tracer

        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            result = agent.process("数据已汇总")
            assert "处理完成" in result
            assert "数据已汇总" in result


# ---------- _call_llm 测试 ----------

class TestCallLLM:
    """测试 _call_llm 方法的 span 属性"""

    def _make_agent_and_capture(self, fresh_dtm):
        """辅助方法：创建 agent 并捕获所有 span"""
        agent = fresh_dtm.TracedAgent("LLM测试")
        tracer = fresh_dtm.tracer
        captured_spans = []

        def capture_span(*args, **kwargs):
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            captured_spans.append(mock_span)
            return mock_span

        return agent, tracer, captured_spans, capture_span

    def test_call_llm_sets_model_name(self, fresh_dtm):
        """_call_llm 应设置 llm.model_name 属性"""
        agent, tracer, captured_spans, capture_fn = self._make_agent_and_capture(fresh_dtm)

        with patch.object(tracer, "start_as_current_span", side_effect=capture_fn):
            agent._call_llm("测试 prompt")

        llm_span = captured_spans[0]  # _call_llm 只创建一个 span
        llm_span.set_attribute.assert_any_call("llm.model_name", "test-model")

    def test_call_llm_sets_invocation_parameters(self, fresh_dtm):
        """_call_llm 应设置 llm.invocation_parameters 为 JSON 字符串"""
        agent, tracer, captured_spans, capture_fn = self._make_agent_and_capture(fresh_dtm)

        with patch.object(tracer, "start_as_current_span", side_effect=capture_fn):
            agent._call_llm("测试")

        llm_span = captured_spans[0]
        found = False
        for c in llm_span.set_attribute.call_args_list:
            if c[0][0] == "llm.invocation_parameters":
                params = json.loads(c[0][1])
                assert "temperature" in params
                assert "max_tokens" in params
                found = True
                break
        assert found, "未找到 llm.invocation_parameters 属性设置"

    def test_call_llm_sets_input_output_on_span(self, fresh_dtm):
        """_call_llm 应通过 span.set_input 和 span.set_output 记录输入输出"""
        agent, tracer, captured_spans, capture_fn = self._make_agent_and_capture(fresh_dtm)

        with patch.object(tracer, "start_as_current_span", side_effect=capture_fn):
            agent._call_llm("你好世界")

        llm_span = captured_spans[0]
        llm_span.set_input.assert_called_once()
        llm_span.set_output.assert_called_once()

    def test_call_llm_returns_response_with_prefix(self, fresh_dtm):
        """_call_llm 应返回模型响应"""
        agent, tracer, _, capture_fn = self._make_agent_and_capture(fresh_dtm)

        with patch.object(tracer, "start_as_current_span", side_effect=capture_fn):
            result = agent._call_llm("请分析这段文本")
            assert isinstance(result, str)
            assert len(result) > 0

    def test_call_llm_sets_token_counts(self, fresh_dtm):
        """_call_llm 应设置 token 用量属性"""
        agent, tracer, captured_spans, capture_fn = self._make_agent_and_capture(fresh_dtm)
        prompt = "这是一段测试文本"

        with patch.object(tracer, "start_as_current_span", side_effect=capture_fn):
            agent._call_llm(prompt)

        llm_span = captured_spans[0]
        set_attr_calls = {c[0][0]: c[0][1] for c in llm_span.set_attribute.call_args_list}

        assert "llm.token_count.prompt" in set_attr_calls
        assert "llm.token_count.completion" in set_attr_calls
        # prompt token 数应约等于字符数 // 4
        assert set_attr_calls["llm.token_count.prompt"] == len(prompt) // 4
        # completion token 数应大于 0
        assert set_attr_calls["llm.token_count.completion"] > 0

    def test_call_llm_wraps_model_call_inside_span(self, fresh_dtm):
        """真实模型调用应发生在 LLM span 上下文内部，才能记录真实耗时"""
        agent = fresh_dtm.TracedAgent("LLM测试")
        tracer = fresh_dtm.tracer
        span_active = {"value": False}
        mock_span = MagicMock()

        class SpanContext:
            def __enter__(self_inner):
                span_active["value"] = True
                return mock_span

            def __exit__(self_inner, exc_type, exc, tb):
                span_active["value"] = False
                return False

        def fake_call_model(*args, **kwargs):
            assert span_active["value"] is True
            return "测试模型响应"

        with patch.object(tracer, "start_as_current_span", return_value=SpanContext()):
            with patch.object(fresh_dtm, "call_model", side_effect=fake_call_model):
                result = agent._call_llm("测试 prompt")

        assert result == "测试模型响应"


# ---------- @tracer.tool 装饰器函数测试 ----------

class TestToolFunctions:
    """测试 @tracer.tool 装饰的函数"""

    def test_query_order_returns_dict(self, fresh_dtm):
        """query_order 应返回包含订单信息的字典"""
        tracer = fresh_dtm.tracer
        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            result = fresh_dtm.query_order("ORD-001")
            assert isinstance(result, dict)
            assert result["order_id"] == "ORD-001"
            assert "status" in result
            assert "amount" in result

    def test_check_inventory_returns_dict(self, fresh_dtm):
        """check_inventory 应返回包含库存信息的字典"""
        tracer = fresh_dtm.tracer
        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            result = fresh_dtm.check_inventory("PRD-002")
            assert isinstance(result, dict)
            assert result["product_id"] == "PRD-002"
            assert "stock" in result

    def test_lookup_logistics_returns_dict(self, fresh_dtm):
        """lookup_logistics 应返回包含物流信息的字典"""
        tracer = fresh_dtm.tracer
        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            result = fresh_dtm.lookup_logistics("ORD-001")
            assert isinstance(result, dict)
            assert result["order_id"] == "ORD-001"
            assert "carrier" in result
            assert "status" in result

    def test_tool_functions_can_be_called_directly(self, fresh_dtm):
        """工具函数应可以直接调用，不需要在智能体上下文中"""
        tracer = fresh_dtm.tracer
        with patch.object(tracer, "start_as_current_span") as mock_span_ctx:
            mock_span = MagicMock()
            mock_span.__enter__ = MagicMock(return_value=mock_span)
            mock_span.__exit__ = MagicMock(return_value=False)
            mock_span_ctx.return_value = mock_span

            order = fresh_dtm.query_order("O1")
            inv = fresh_dtm.check_inventory("P1")
            logi = fresh_dtm.lookup_logistics("O1")
            assert all(isinstance(r, dict) for r in [order, inv, logi])
