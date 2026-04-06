#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 - A2A协议官方SDK演示

演示如何基于 a2a-sdk 构建真实 A2A (Agent-to-Agent) 协议通信的智能体：
- 服务端：A2AStarletteApplication + AgentExecutor，通过 HTTP/JSON-RPC 暴露智能体能力
- 客户端：A2ACardResolver 发现 Agent Card + A2AClient 发送任务请求
- Agent Card：通过 /.well-known/agent-card.json 标准路径发布智能体身份信息
- 任务生命周期：submitted → working → completed，通过 EventQueue 推送状态事件

本示例在单个文件中同时启动服务端和客户端，演示完整的 A2A 协议通信链路。

SDK 文档：https://github.com/a2aproject/A2A
"""

import asyncio
import json
import sys
import os
import threading
import time
from uuid import uuid4

import httpx
import uvicorn
from a2a.client import A2ACardResolver
from a2a.client.client import ClientConfig
from a2a.client.client_factory import ClientFactory
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.apps import A2AStarletteApplication
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    DataPart,
    Message,
    Role,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatus,
    TaskStatusUpdateEvent,
    TextPart,
)
from a2a.utils.artifact import new_text_artifact
from a2a.utils.message import new_agent_text_message
from a2a.utils.task import new_task

# 引入 model_tools
current_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_root = os.path.dirname(os.path.dirname(current_dir))
if companion_code_root not in sys.path:
    sys.path.append(companion_code_root)

try:
    from model_tools.model_client import create_client
except ImportError:
    print("Warning: model_tools not found.")
    sys.exit(1)

# --- 常量 ---
HOST = "127.0.0.1"
PORT = 9999
BASE_URL = f"http://{HOST}:{PORT}"


# --- AgentExecutor 实现 ---

class GitHubAgentExecutor(AgentExecutor):
    """
    GitHub 仓库搜索智能体执行器。

    继承 a2a-sdk 的 AgentExecutor 抽象类，实现 execute() 方法。
    A2A SDK 会自动管理 JSON-RPC 请求解析、Task 生命周期和 HTTP 响应，
    开发者只需关注业务逻辑并通过 EventQueue 推送事件。
    """

    def __init__(self):
        self.client = create_client()

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        # get_user_input() 自动从 Message.parts 中提取文本，返回字符串
        query = context.get_user_input()
        print(f"[Server] 收到任务 {context.task_id}: 搜索 '{query}'")

        # 创建或复用 Task 对象
        task = context.current_task or new_task(context.message)
        await event_queue.enqueue_event(task)

        # 推送 working 状态（final=False 表示任务未结束）
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                final=False,
                status=TaskStatus(
                    state=TaskState.working,
                    message=new_agent_text_message("正在搜索..."),
                ),
            )
        )

        # 调用大模型获取搜索结果
        system_prompt = (
            "你是一个专业的 GitHub Search 模拟器。"
            "用户输入查询关键词，你需要返回 2-3 个真实存在的、相关的 GitHub 仓库信息。"
            "请以 JSON 列表格式返回，包含 'name' (owner/repo), 'stars' (int), "
            "'description' (str) 字段。"
            "不要输出多余的解释文本，只输出 JSON。"
        )
        print("  [Brain] 正在调用大模型进行语义搜索...")
        try:
            llm_response = self.client.call_model(
                prompt=f"搜索查询: {query}",
                system_prompt=system_prompt,
                temperature=0.1,
            )
        except Exception as e:
            await event_queue.enqueue_event(
                TaskStatusUpdateEvent(
                    task_id=context.task_id,
                    context_id=context.context_id,
                    final=True,
                    status=TaskStatus(state=TaskState.failed),
                )
            )
            raise

        # 推送结果 Artifact
        artifact = new_text_artifact(
            name=f"关于 '{query}' 的搜索结果",
            text=llm_response,
        )
        await event_queue.enqueue_event(
            TaskArtifactUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                artifact=artifact,
            )
        )

        # 推送 completed 状态（final=True 表示任务结束）
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                final=True,
                status=TaskStatus(state=TaskState.completed),
            )
        )

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        raise Exception("cancel not supported")


# --- 构建服务端 ---

def build_server():
    """
    构建 A2A 服务端应用。

    A2AStarletteApplication 是官方 SDK 提供的服务端封装，
    它基于 Starlette/ASGI 框架，自动处理：
    - Agent Card 发布（/.well-known/agent-card.json）
    - JSON-RPC 2.0 请求解析与路由
    - SSE 流式推送（message/stream 端点）
    - Task 生命周期管理
    """
    skill = AgentSkill(
        id="search_repos",
        name="GitHub 仓库搜索",
        description="使用大模型搜索相关的 GitHub 仓库",
        tags=["github", "search", "repos"],
        examples=["multi-agent frameworks", "python web framework"],
    )

    agent_card = AgentCard(
        name="GitHub Helper Agent",
        description="使用大模型协助查询 GitHub 仓库信息",
        url=BASE_URL,
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        supported_interfaces=[
            AgentInterface(
                transport="JSONRPC",
                url=BASE_URL,
            )
        ],
        skills=[skill],
    )

    request_handler = DefaultRequestHandler(
        agent_executor=GitHubAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )

    server = A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    )
    return server


# --- 客户端请求 ---

async def run_client():
    """
    演示 A2A 客户端如何发现智能体并发送任务。

    通信流程：
    1. A2ACardResolver 通过 HTTP GET /.well-known/agent-card.json 获取 Agent Card
    2. ClientFactory 根据 Agent Card 创建 A2AClient 实例
    3. A2AClient.send_message() 通过 HTTP POST 发送 JSON-RPC 请求
    4. 服务端处理任务，通过 SSE 推送状态事件，客户端流式接收结果
    """
    print("\n--- 客户端发起请求 ---")
    async with httpx.AsyncClient(timeout=120) as httpx_client:
        # Step 1: 发现 Agent Card
        print(f"[Client] 正在获取 Agent Card from {BASE_URL}...")
        resolver = A2ACardResolver(
            httpx_client=httpx_client,
            base_url=BASE_URL,
        )
        card = await resolver.get_agent_card()
        print(f"[Client] 发现智能体: {card.name} (v{card.version})")
        print(f"[Client] 能力: {[s.name for s in card.skills]}")

        # Step 2: 构建 A2A Message 并发送
        # a2a-sdk 的 send_message() 直接接收 Message 对象，
        # SDK 内部会自动包装为 JSON-RPC 2.0 格式的 SendMessageRequest。
        client_factory = ClientFactory(config=ClientConfig(
            streaming=True,
            httpx_client=httpx_client,
        ))
        client = client_factory.create(card)

        message = Message(
            role=Role.user,
            parts=[TextPart(text="multi-agent frameworks")],
            message_id=uuid4().hex,
        )
        print("[Client] 发送搜索请求: 'multi-agent frameworks'")

        # Step 3: 流式接收响应
        async for chunk in client.send_message(message):
            task, _ = chunk
            print(f"[Client] 任务 {task.id} | 状态: {task.status.state if task.status else 'unknown'}")
            if task.artifacts:
                for artifact in task.artifacts:
                    print(f"[Client] Artifact: {artifact.name}")
                    for part in artifact.parts:
                        if isinstance(part, TextPart) and part.text:
                            print(f"[Client] 结果:\n{part.text}")
                        elif isinstance(part, DataPart) and part.data:
                            print(f"[Client] 结果:\n{json.dumps(part.data, indent=2, ensure_ascii=False)}")

        await client.close()


# --- 主入口（单文件一键运行）---

def start_server():
    """在后台线程中启动 uvicorn 服务"""
    server = build_server()
    app = server.build()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


async def main():
    print("=" * 60)
    print("A2A 协议官方 SDK 演示")
    print("=" * 60)

    # 后台线程启动服务端
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    # 等待服务端就绪
    for _ in range(30):
        try:
            async with httpx.AsyncClient() as c:
                r = await c.get(f"{BASE_URL}/.well-known/agent-card.json", timeout=1)
                if r.status_code == 200:
                    print(f"[Server] A2A 服务已启动: {BASE_URL}")
                    break
        except Exception:
            pass
        time.sleep(0.3)
    else:
        print("[Error] 服务端启动超时")
        sys.exit(1)

    # 运行客户端
    await run_client()

    print("\n--- 演示完成 ---")
    print("本示例演示了完整的 A2A 协议通信链路：")
    print("  1. 服务端通过 A2AStarletteApplication 暴露 HTTP/JSON-RPC 端点")
    print("  2. 客户端通过 A2ACardResolver 发现 Agent Card")
    print("  3. 客户端通过 A2AClient 发送 SendMessageRequest")
    print("  4. 服务端 AgentExecutor 处理任务并推送事件")
    print("  5. 客户端流式接收 Task 状态更新和 Artifact 结果")


if __name__ == "__main__":
    asyncio.run(main())
