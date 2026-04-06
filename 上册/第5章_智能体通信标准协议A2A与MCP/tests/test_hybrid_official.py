#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 A2A+MCP 混合架构演示 - 单元测试

覆盖：query_inventory / query_inventory_sql FastMCP 工具函数、
InventoryAgentExecutor 执行逻辑（mock LLM + 真实 MCP 工具调用）、
build_server() 服务构建、Agent Card 验证。
"""

import asyncio
import json
import pytest
import sys
import os
from unittest.mock import MagicMock, patch

# 路径设置：确保能 import 演示代码和 model_tools
_chapter_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_companion_root = os.path.dirname(os.path.dirname(_chapter_dir))
for p in (_chapter_dir, _companion_root):
    if p not in sys.path:
        sys.path.insert(0, p)

from a2a.types import (
    AgentCard,
    Message,
    TextPart,
    MessageSendParams,
    Role,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
    TaskArtifactUpdateEvent,
)
from a2a.server.agent_execution import RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue

from hybrid_official_demo import (
    query_inventory,
    query_inventory_sql,
    db_mcp,
    InventoryAgentExecutor,
    build_server,
)


# ===================== 辅助函数 =====================


def _make_context(user_text: str = "P-101") -> RequestContext:
    """构造一个 RequestContext，内含一条用户消息。"""
    msg = Message(
        role=Role.user,
        parts=[TextPart(text=user_text)],
        message_id="msg-test",
    )
    params = MessageSendParams(message=msg)
    return RequestContext(request=params, task_id="task-1", context_id="ctx-1")


async def _collect_events(queue: EventQueue, max_events: int = 10) -> list:
    """从 EventQueue 中收集所有事件。"""
    events = []
    for _ in range(max_events):
        try:
            evt = await asyncio.wait_for(queue.dequeue_event(), timeout=0.2)
            events.append(evt)
        except asyncio.TimeoutError:
            break
    return events


def _find_status(events: list, state: TaskState):
    """从事件列表中找到指定状态的 TaskStatusUpdateEvent。"""
    for e in events:
        if isinstance(e, TaskStatusUpdateEvent) and e.status.state == state:
            return e
    return None


# ===================== query_inventory 精确查询工具测试 =====================


class TestQueryInventoryTool:
    """query_inventory(product_id) 直接调用测试（不经过 MCP 协议层）"""

    def test_p101_stock(self):
        """按产品 ID 查询 P-101 库存应返回 500"""
        result = query_inventory(product_id="P-101")
        assert len(result) == 1
        assert result[0]["stock"] == 500

    def test_p102_stock(self):
        """按产品 ID 查询 P-102 库存应返回 10"""
        result = query_inventory(product_id="P-102")
        assert len(result) == 1
        assert result[0]["stock"] == 10

    def test_nonexistent(self):
        """查询不存在的产品返回空列表"""
        result = query_inventory(product_id="P-999")
        assert len(result) == 0

    def test_result_is_dict_list(self):
        """返回值应为字典列表"""
        result = query_inventory(product_id="P-101")
        assert isinstance(result[0], dict)
        assert "stock" in result[0]


# ===================== query_inventory_sql 通用查询工具测试 =====================


class TestQueryInventorySQLTool:
    """query_inventory_sql(sql) 直接调用测试（降级路径使用）"""

    def test_all_records(self):
        """查询全表应返回两条预置数据"""
        result = query_inventory_sql(sql="SELECT * FROM inventory")
        assert len(result) == 2

    def test_p101_by_sql(self):
        """通过 SQL 查询 P-101 应返回 500"""
        result = query_inventory_sql(
            sql="SELECT stock FROM inventory WHERE product_id = 'P-101'"
        )
        assert result[0]["stock"] == 500

    def test_invalid_sql(self):
        """非法 SQL 应返回包含 error 键的结果"""
        result = query_inventory_sql(sql="INVALID SQL STATEMENT")
        assert len(result) == 1
        assert "error" in result[0]


# ===================== FastMCP call_tool 协议层测试 =====================


class TestFastMCPProtocol:
    """通过 FastMCP.call_tool 验证 MCP 协议层返回格式"""

    def test_tool_registered_in_fastmcp(self):
        """工具函数应已注册到 FastMCP 服务器"""
        assert db_mcp.name == "InventoryDB"

    @pytest.mark.asyncio
    async def test_call_tool_product_id(self):
        """通过 MCP 协议调用 query_inventory，验证返回格式（ToolResult.content）"""
        raw = await db_mcp.call_tool("query_inventory", {"product_id": "P-101"})
        # fastmcp 将工具返回值序列化为单个 JSON 字符串
        assert len(raw.content) == 1
        data = json.loads(raw.content[0].text)
        assert data[0]["stock"] == 500

    @pytest.mark.asyncio
    async def test_call_tool_sql(self):
        """通过 MCP 协议调用 query_inventory_sql，验证多行结果"""
        raw = await db_mcp.call_tool(
            "query_inventory_sql",
            {"sql": "SELECT * FROM inventory"},
        )
        # fastmcp 将整个结果列表序列化为单个 JSON 字符串
        assert len(raw.content) == 1
        rows = json.loads(raw.content[0].text)
        assert len(rows) == 2
        assert any(r["product_id"] == "P-101" for r in rows)


# ===================== InventoryAgentExecutor 测试 =====================


class TestInventoryAgentExecutor:
    """InventoryAgentExecutor 测试：mock LLM，通过真实 MCP 工具查询数据库"""

    @patch("hybrid_official_demo.create_client")
    def test_init(self, mock_create):
        mock_create.return_value = MagicMock()
        executor = InventoryAgentExecutor()
        assert executor.client is not None

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_product_id_path(self, mock_create):
        """LLM 成功提取产品 ID，走精确查询路径"""
        mock_client = MagicMock()
        mock_client.call_model.return_value = "P-101"
        mock_create.return_value = mock_client

        executor = InventoryAgentExecutor()
        ctx = _make_context("P-101")
        queue = EventQueue()
        child = queue.tap()

        await executor.execute(ctx, queue)

        events = await _collect_events(child)
        artifact_events = [e for e in events if isinstance(e, TaskArtifactUpdateEvent)]
        assert len(artifact_events) == 1

        result = json.loads(artifact_events[0].artifact.parts[0].root.text)
        assert result["available_stock"] == 500

        completed = _find_status(events, TaskState.completed)
        assert completed is not None
        assert completed.final

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_product_id_not_found(self, mock_create):
        """产品 ID 存在但无库存记录时，available_stock 应为 0"""
        mock_client = MagicMock()
        mock_client.call_model.return_value = "P-999"
        mock_create.return_value = mock_client

        executor = InventoryAgentExecutor()
        ctx = _make_context("P-999")
        queue = EventQueue()
        child = queue.tap()

        await executor.execute(ctx, queue)

        events = await _collect_events(child)
        artifact_events = [e for e in events if isinstance(e, TaskArtifactUpdateEvent)]
        result = json.loads(artifact_events[0].artifact.parts[0].root.text)
        assert result["available_stock"] == 0

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_fallback_sql_path(self, mock_create):
        """LLM 未能提取产品 ID，降级为 SQL 模式"""
        mock_client = MagicMock()
        # 第一次调用返回无法通过校验的值，触发降级
        # 第二次调用返回 SQL 语句
        mock_client.call_model.side_effect = [
            "I don't know what product you mean",
            "SELECT stock FROM inventory WHERE product_id = 'P-101'",
        ]
        mock_create.return_value = mock_client

        executor = InventoryAgentExecutor()
        ctx = _make_context("查询 P-101 的库存")
        queue = EventQueue()
        child = queue.tap()

        await executor.execute(ctx, queue)

        events = await _collect_events(child)
        artifact_events = [e for e in events if isinstance(e, TaskArtifactUpdateEvent)]
        assert len(artifact_events) == 1
        result = json.loads(artifact_events[0].artifact.parts[0].root.text)
        assert result["available_stock"] == 500

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_strips_markdown_from_sql(self, mock_create):
        """降级 SQL 路径：LLM 返回带 ```sql 标记时应能正确剥离"""
        mock_client = MagicMock()
        mock_client.call_model.side_effect = [
            "UNKNOWN",
            "```sql\nSELECT stock FROM inventory WHERE product_id = 'P-101'\n```",
        ]
        mock_create.return_value = mock_client

        executor = InventoryAgentExecutor()
        ctx = _make_context("P-101")
        queue = EventQueue()
        child = queue.tap()

        await executor.execute(ctx, queue)

        events = await _collect_events(child)
        artifact_events = [e for e in events if isinstance(e, TaskArtifactUpdateEvent)]
        result = json.loads(artifact_events[0].artifact.parts[0].root.text)
        assert result["available_stock"] == 500

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_pushes_working_before_completed(self, mock_create):
        """事件顺序：先 working，后 completed"""
        mock_client = MagicMock()
        mock_client.call_model.return_value = "P-101"
        mock_create.return_value = mock_client

        executor = InventoryAgentExecutor()
        ctx = _make_context("P-101")
        queue = EventQueue()
        child = queue.tap()

        await executor.execute(ctx, queue)

        events = await _collect_events(child)
        status_events = [e for e in events if isinstance(e, TaskStatusUpdateEvent)]
        states = [e.status.state for e in status_events]

        assert TaskState.working in states
        assert TaskState.completed in states
        assert states.index(TaskState.working) < states.index(TaskState.completed)

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_db_raw_response_in_artifact(self, mock_create):
        """Artifact 应包含原始数据库响应（db_raw_response 字段）"""
        mock_client = MagicMock()
        mock_client.call_model.return_value = "P-101"
        mock_create.return_value = mock_client

        executor = InventoryAgentExecutor()
        ctx = _make_context("P-101")
        queue = EventQueue()
        child = queue.tap()

        await executor.execute(ctx, queue)

        events = await _collect_events(child)
        artifact_events = [e for e in events if isinstance(e, TaskArtifactUpdateEvent)]
        result = json.loads(artifact_events[0].artifact.parts[0].root.text)
        assert "db_raw_response" in result
        assert isinstance(result["db_raw_response"], list)

    @patch("hybrid_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_cancel_raises(self, mock_create):
        """cancel() 应抛出异常"""
        mock_create.return_value = MagicMock()
        executor = InventoryAgentExecutor()
        ctx = _make_context()
        queue = EventQueue()

        with pytest.raises(Exception, match="cancel not supported"):
            await executor.cancel(ctx, queue)


# ===================== build_server 测试 =====================


class TestBuildServer:
    """build_server() 集成测试"""

    def test_returns_a2a_starlette_application(self):
        server = build_server()
        assert isinstance(server, A2AStarletteApplication)

    def test_agent_card_name_and_version(self):
        server = build_server()
        assert server.agent_card.name == "Inventory Agent"
        assert server.agent_card.version == "1.0.0"
        assert "MCP" in server.agent_card.description

    def test_agent_card_skill(self):
        server = build_server()
        assert len(server.agent_card.skills) == 1
        assert server.agent_card.skills[0].id == "inventory_check"
        assert server.agent_card.skills[0].name == "库存查询"

    def test_agent_card_capabilities_streaming(self):
        server = build_server()
        assert server.agent_card.capabilities.streaming is True

    def test_build_returns_asgi_app(self):
        server = build_server()
        app = server.build()
        assert hasattr(app, "__call__")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
