#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 A2A协议官方SDK演示 - 单元测试

覆盖：a2a-sdk 数据模型（AgentSkill, AgentCard, AgentInterface, AgentCapabilities, TaskState）、
GitHubAgentExecutor 执行逻辑（mock LLM，验证 EventQueue 事件推送）、
build_server() 服务构建。
"""

import asyncio
import pytest
import sys
import os
import json
from unittest.mock import MagicMock, patch

# 路径设置：确保能 import 演示代码和 model_tools
_chapter_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_companion_root = os.path.dirname(os.path.dirname(_chapter_dir))
for p in (_chapter_dir, _companion_root):
    if p not in sys.path:
        sys.path.insert(0, p)

from a2a.types import (
    AgentCard,
    AgentSkill,
    AgentCapabilities,
    AgentInterface,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
    TaskArtifactUpdateEvent,
    Message,
    TextPart,
    MessageSendParams,
    Role,
)
from a2a.server.agent_execution import RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue

from a2a_official_demo import GitHubAgentExecutor, build_server


# ===================== 辅助函数 =====================


def _make_context(user_text: str = "multi-agent frameworks") -> RequestContext:
    """构造一个 RequestContext，内含一条用户消息。"""
    msg = Message(
        role=Role.user,
        parts=[TextPart(text=user_text)],
        message_id="msg-test",
    )
    params = MessageSendParams(message=msg)
    return RequestContext(request=params, task_id="task-1", context_id="ctx-1")


# ===================== a2a-sdk 数据模型测试 =====================


class TestAgentSkill:
    """AgentSkill 模型测试"""

    def test_required_fields(self):
        skill = AgentSkill(
            id="s1",
            name="测试技能",
            description="用于单元测试的技能",
            tags=["test"],
        )
        assert skill.id == "s1"
        assert skill.name == "测试技能"
        assert skill.description == "用于单元测试的技能"

    def test_with_tags(self):
        skill = AgentSkill(
            id="s2",
            name="搜索",
            description="搜索能力",
            tags=["search", "query"],
        )
        assert skill.tags == ["search", "query"]

    def test_with_examples(self):
        skill = AgentSkill(
            id="s3",
            name="搜索",
            description="搜索",
            tags=["search"],
            examples=["multi-agent", "python"],
        )
        assert skill.examples == ["multi-agent", "python"]


class TestAgentCard:
    """AgentCard 模型测试"""

    def test_required_fields(self):
        skill = AgentSkill(id="k1", name="技能", description="描述", tags=["t"])
        card = AgentCard(
            name="Test Agent",
            description="测试智能体",
            url="http://localhost:8000",
            version="1.0.0",
            default_input_modes=["text"],
            default_output_modes=["text"],
            skills=[skill],
            capabilities=AgentCapabilities(),
        )
        assert card.name == "Test Agent"
        assert card.url == "http://localhost:8000"
        assert card.version == "1.0.0"

    def test_with_skills(self):
        skill = AgentSkill(id="k1", name="技能", description="描述", tags=["t"])
        card = AgentCard(
            name="Agent",
            description="D",
            url="http://localhost",
            version="1.0",
            default_input_modes=["text"],
            default_output_modes=["text"],
            skills=[skill],
            capabilities=AgentCapabilities(),
        )
        assert len(card.skills) == 1
        assert card.skills[0].id == "k1"

    def test_with_capabilities(self):
        caps = AgentCapabilities(streaming=True)
        skill = AgentSkill(id="k1", name="技能", description="描述", tags=["t"])
        card = AgentCard(
            name="Agent",
            description="D",
            url="http://localhost",
            version="1.0",
            default_input_modes=["text"],
            default_output_modes=["text"],
            capabilities=caps,
            skills=[skill],
        )
        assert card.capabilities.streaming is True


class TestAgentInterface:
    """AgentInterface 模型测试"""

    def test_required_fields(self):
        iface = AgentInterface(transport="JSONRPC", url="http://localhost:8000")
        assert iface.transport == "JSONRPC"
        assert iface.url == "http://localhost:8000"


class TestAgentCapabilities:
    """AgentCapabilities 模型测试"""

    def test_streaming_true(self):
        caps = AgentCapabilities(streaming=True)
        assert caps.streaming is True

    def test_streaming_false(self):
        caps = AgentCapabilities(streaming=False)
        assert caps.streaming is False

    def test_default_no_streaming(self):
        caps = AgentCapabilities()
        assert caps.streaming is None


class TestTaskState:
    """TaskState 枚举值测试"""

    def test_submitted(self):
        assert TaskState.submitted.value == "submitted"

    def test_working(self):
        assert TaskState.working.value == "working"

    def test_completed(self):
        assert TaskState.completed.value == "completed"

    def test_failed(self):
        assert TaskState.failed.value == "failed"

    def test_input_required(self):
        assert TaskState.input_required.value == "input-required"

    def test_canceled(self):
        assert TaskState.canceled.value == "canceled"

    def test_rejected(self):
        assert TaskState.rejected.value == "rejected"

    def test_auth_required(self):
        assert TaskState.auth_required.value == "auth-required"


# ===================== GitHubAgentExecutor 测试 =====================


class TestGitHubAgentExecutor:
    """GitHubAgentExecutor 测试：mock LLM，验证 EventQueue 事件推送"""

    @patch("a2a_official_demo.create_client")
    def test_init(self, mock_create):
        mock_create.return_value = MagicMock()
        executor = GitHubAgentExecutor()
        assert executor.client is not None

    @patch("a2a_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_pushes_events(self, mock_create):
        """execute() 应依次推送 Task、working、artifact、completed 事件"""
        mock_client = MagicMock()
        mock_client.call_model.return_value = json.dumps(
            [
                {"name": "langchain/langchain", "stars": 90000, "description": "LLM framework"},
            ]
        )
        mock_create.return_value = mock_client

        executor = GitHubAgentExecutor()
        ctx = _make_context("multi-agent frameworks")
        queue = EventQueue()
        child = queue.tap()  # 拍一个子队列来收集事件

        await executor.execute(ctx, queue)

        # 收集子队列中的所有事件
        events = []
        for _ in range(10):
            try:
                evt = await asyncio.wait_for(child.dequeue_event(), timeout=0.2)
                events.append(evt)
            except asyncio.TimeoutError:
                break

        # 验证事件序列
        assert len(events) >= 3  # 至少: Task + working + artifact + completed

        # 第一个事件是 Task 对象
        assert events[0].__class__.__name__ == "Task"

        # 找到 working 状态事件
        working_events = [
            e for e in events
            if isinstance(e, TaskStatusUpdateEvent) and e.status.state == TaskState.working
        ]
        assert len(working_events) == 1
        assert not working_events[0].final  # working 不是最终状态

        # 找到 artifact 事件
        artifact_events = [e for e in events if isinstance(e, TaskArtifactUpdateEvent)]
        assert len(artifact_events) == 1
        assert "multi-agent frameworks" in artifact_events[0].artifact.name

        # 找到 completed 状态事件
        completed_events = [
            e for e in events
            if isinstance(e, TaskStatusUpdateEvent) and e.status.state == TaskState.completed
        ]
        assert len(completed_events) == 1
        assert completed_events[0].final  # completed 是最终状态

    @patch("a2a_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_execute_llm_failure_pushes_failed(self, mock_create):
        """LLM 调用失败时应推送 failed 状态事件"""
        mock_client = MagicMock()
        mock_client.call_model.side_effect = RuntimeError("API down")
        mock_create.return_value = mock_client

        executor = GitHubAgentExecutor()
        ctx = _make_context("fail test")
        queue = EventQueue()
        child = queue.tap()

        # execute 内部会 raise，所以需要 catch
        with pytest.raises(RuntimeError, match="API down"):
            await executor.execute(ctx, queue)

        # 收集事件
        events = []
        for _ in range(10):
            try:
                evt = await asyncio.wait_for(child.dequeue_event(), timeout=0.2)
                events.append(evt)
            except asyncio.TimeoutError:
                break

        # 验证推送了 failed 事件
        failed_events = [
            e for e in events
            if isinstance(e, TaskStatusUpdateEvent) and e.status.state == TaskState.failed
        ]
        assert len(failed_events) == 1
        assert failed_events[0].final

    @patch("a2a_official_demo.create_client")
    @pytest.mark.asyncio
    async def test_cancel_raises(self, mock_create):
        """cancel() 应抛出异常（不支持取消）"""
        mock_create.return_value = MagicMock()
        executor = GitHubAgentExecutor()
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

    def test_agent_card_in_server(self):
        server = build_server()
        assert server.agent_card.name == "GitHub Helper Agent"
        assert server.agent_card.version == "1.0.0"
        assert len(server.agent_card.skills) == 1
        assert server.agent_card.skills[0].id == "search_repos"

    def test_build_returns_asgi_app(self):
        server = build_server()
        app = server.build()
        # A2AStarletteApplication.build() 返回 Starlette app（ASGI callable）
        assert hasattr(app, "__call__")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
