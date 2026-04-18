#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 - A2A与MCP混合架构演示

演示一种"双重角色"的混合智能体架构，结合 A2A 的协作能力与 MCP 的工具能力：
- 外部角色 (A2A Server)：通过 A2AStarletteApplication 暴露 HTTP/JSON-RPC 端点，
  接收来自其他智能体（如编排者）的高层业务委托
- 内部工具层（教学简化）：在同一进程内调用 FastMCP 注册的工具函数执行数据库查询
- 场景演示：库存智能体接收 A2A 询价请求，通过 MCP 工具查询数据库并返回结果

本示例在单个文件中同时启动 A2A 服务端和客户端，演示一条教学化的混合业务链路：
1. 客户端通过 A2ACardResolver 发现库存智能体的 Agent Card
2. 客户端通过 A2AClient 发送库存查询任务（JSON-RPC over HTTP）
3. 服务端 AgentExecutor 接收任务，优先提取产品 ID，必要时降级生成 SQL
4. 服务端在同进程内通过 FastMCP 工具执行 SQL 查询数据库
5. 服务端将结果封装为 Artifact 通过 A2A 协议返回给客户端
"""

import asyncio
import json
import sqlite3
import sys
import os
import threading
import time
from uuid import uuid4

import httpx
import uvicorn
from fastmcp import FastMCP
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
PORT = 9998
BASE_URL = f"http://{HOST}:{PORT}"


# --- MCP 工具层定义（教学简化：同进程内直接调用 FastMCP 工具）---

db_mcp = FastMCP("InventoryDB")

# 演示用数据库 fixture：使用 SQLite ":memory:" 模式在内存中建库，
# 预置两条固定库存数据，用于演示库存查询链路。
_db_conn = sqlite3.connect(":memory:", check_same_thread=False)
_db_conn.execute("CREATE TABLE inventory (product_id TEXT, stock INTEGER)")
_db_conn.execute("INSERT INTO inventory VALUES ('P-101', 500)")
_db_conn.execute("INSERT INTO inventory VALUES ('P-102', 10)")
_db_conn.commit()


@db_mcp.tool()
def query_inventory(product_id: str) -> list:
    """
    查询指定产品的库存数量。
    Args:
        product_id: 产品 ID。
    """
    print(f"  [MCP] 执行 Tool 'query_inventory' | product_id: {product_id}")
    try:
        cursor = _db_conn.cursor()
        cursor.execute(
            "SELECT stock FROM inventory WHERE product_id = ?", (product_id,)
        )
        columns = [col[0] for col in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
    except Exception as e:
        return [{"error": str(e)}]


@db_mcp.tool()
def query_inventory_sql(sql: str) -> list:
    """
    执行自定义 SQL 查询，返回结构化结果列表。仅供大模型生成 SQL 后调用。
    Args:
        sql: 要执行的 SQL 查询语句。
    """
    print(f"  [MCP] 执行 Tool 'query_inventory_sql' | SQL: {sql}")
    try:
        cursor = _db_conn.cursor()
        cursor.execute(sql)
        columns = [col[0] for col in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]
    except Exception as e:
        return [{"error": str(e)}]


# --- 混合智能体 AgentExecutor（A2A Server + 同进程 FastMCP 工具层）---

class InventoryAgentExecutor(AgentExecutor):
    """
    库存智能体执行器：双重角色架构。

    对外通过 A2A 协议（JSON-RPC over HTTP）接收任务委托，
    对内以教学简化方式直接调用 FastMCP 注册工具执行数据库查询。

    处理流程：
    1. 接收 A2A 任务，从 Message 中提取产品 ID
    2. 优先从用户消息中提取产品 ID，必要时降级生成 SQL
    3. 通过 FastMCP 工具执行数据库查询
    4. 将结果封装为 A2A Artifact 返回（A2A Response）
    """

    def __init__(self):
        self.client = create_client()

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        # 从 A2A Message 中提取用户请求
        query = context.get_user_input()
        print(f"[Server] 收到任务 {context.task_id}: {query}")

        # 创建或复用 Task
        task = context.current_task or new_task(context.message)
        await event_queue.enqueue_event(task)

        # 推送 working 状态
        await event_queue.enqueue_event(
            TaskStatusUpdateEvent(
                task_id=context.task_id,
                context_id=context.context_id,
                final=False,
                status=TaskStatus(
                    state=TaskState.working,
                    message=new_agent_text_message("正在查询库存..."),
                ),
            )
        )

        try:
            # Step 1: Reasoning — 调用大模型从自然语言中提取 product_id
            print("  [Brain] 正在分析用户请求，提取产品 ID...")
            system_prompt = (
                "用户消息中包含一个产品 ID（格式如 P-101、A-200）。"
                "请提取该产品 ID，只返回产品 ID 本身，不要输出任何解释。"
                "如果消息中没有产品 ID，返回文字 UNKNOWN。"
            )
            llm_response = self.client.call_model(
                prompt=query,
                system_prompt=system_prompt,
                temperature=0.0,
            ).strip()

            # 校验大模型返回值：必须是简短的字母数字组合（排除 UNKNOWN），否则降级
            cleaned = llm_response.strip().upper()
            resolved_product_id = None
            if (cleaned and cleaned != "UNKNOWN"
                    and len(cleaned) <= 20
                    and cleaned.replace("-", "").replace("_", "").isalnum()):
                product_id = cleaned
                resolved_product_id = product_id
                print(f"  [Brain] 提取产品 ID: {product_id}")
                # 提取成功，用精确查询
                print(f"  [MCP] 调用工具查询产品 '{product_id}' 的库存...")
                raw_result = await db_mcp.call_tool("query_inventory", {"product_id": product_id})
            else:
                # 大模型提取失败，降级：让大模型生成 SQL，用通用查询工具
                print(f"  [Brain] 大模型未能提取产品 ID，降级为 SQL 模式...")
                sql_system_prompt = (
                    "你是一个 SQL 生成工具。"
                    "数据库表名为 'inventory'，字段有 'product_id' (TEXT) 和 'stock' (INTEGER)。"
                    "你必须且只能返回一条纯 SQL SELECT 语句，不要输出任何其他文字。"
                )
                sql_query = self.client.call_model(
                    prompt=query,
                    system_prompt=sql_system_prompt,
                    temperature=0.0,
                ).strip().replace("```sql", "").replace("```", "").strip()
                if ";" in sql_query:
                    sql_query = sql_query.split(";")[0].strip() + ";"
                print(f"  [Brain] 降级为 SQL 模式: {sql_query[:80]}")
                raw_result = await db_mcp.call_tool("query_inventory_sql", {"sql": sql_query})
            db_result = (
                json.loads(raw_result.content[0].text)
                if raw_result.content else []
            )

            if db_result and isinstance(db_result[0], dict) and "error" in db_result[0]:
                raise ValueError(f"MCP 查询失败: {db_result[0]['error']}")

            stock_level = (
                db_result[0].get("stock", 0)
                if db_result and "stock" in db_result[0]
                else 0
            )

            # Step 3: A2A Response — 封装为 Artifact 返回
            result_data = {
                "product_id": resolved_product_id,
                "original_query": query,
                "available_stock": stock_level,
                "db_raw_response": db_result,
            }

            await event_queue.enqueue_event(
                TaskArtifactUpdateEvent(
                    task_id=context.task_id,
                    context_id=context.context_id,
                    artifact=new_text_artifact(
                        name=f"产品 {query} 的库存查询结果",
                        text=json.dumps(result_data, ensure_ascii=False, indent=2),
                    ),
                )
            )

            await event_queue.enqueue_event(
                TaskStatusUpdateEvent(
                    task_id=context.task_id,
                    context_id=context.context_id,
                    final=True,
                    status=TaskStatus(state=TaskState.completed),
                )
            )

        except Exception as e:
            print(f"  [Error] 处理失败: {e}")
            await event_queue.enqueue_event(
                TaskStatusUpdateEvent(
                    task_id=context.task_id,
                    context_id=context.context_id,
                    final=True,
                    status=TaskStatus(state=TaskState.failed),
                )
            )

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        raise Exception("cancel not supported")


# --- 构建服务端 ---

def build_server():
    """构建 A2A 混合服务端应用（A2A + MCP）"""
    skill = AgentSkill(
        id="inventory_check",
        name="库存查询",
        description="查询产品库存数量，输入产品 ID 返回当前库存",
        tags=["inventory", "stock", "query"],
        examples=["P-101", "查询产品 P-101 的库存"],
    )

    agent_card = AgentCard(
        name="Inventory Agent",
        description="库存管理智能体，通过 MCP 工具查询数据库",
        url=BASE_URL,
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        supported_interfaces=[
            AgentInterface(transport="JSONRPC", url=BASE_URL)
        ],
        skills=[skill],
    )

    request_handler = DefaultRequestHandler(
        agent_executor=InventoryAgentExecutor(),
        task_store=InMemoryTaskStore(),
    )

    server = A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    )
    return server


# --- 客户端请求 ---

async def run_client():
    """演示客户端如何通过 A2A 协议查询库存"""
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

        # Step 2: 发送库存查询任务
        client_factory = ClientFactory(config=ClientConfig(
            streaming=True,
            httpx_client=httpx_client,
        ))
        client = client_factory.create(card)

        message = Message(
            role=Role.user,
            parts=[TextPart(text="P-101")],
            message_id=uuid4().hex,
        )
        print("[Client] 发送库存查询请求: 'P-101'")

        # Step 3: 流式接收响应
        async for chunk in client.send_message(message):
            task, _ = chunk
            state = task.status.state if task.status else "unknown"
            print(f"[Client] 任务 {task.id} | 状态: {state}")
            if task.artifacts:
                for artifact in task.artifacts:
                    print(f"[Client] Artifact: {artifact.name}")
                    for part in artifact.parts:
                        if isinstance(part, TextPart) and part.text:
                            print(f"[Client] 结果:\n{part.text}")

        await client.close()


# --- 主入口（单文件一键运行）---

def start_server():
    """在后台线程中启动 uvicorn 服务"""
    server = build_server()
    app = server.build()
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


async def main():
    print("=" * 60)
    print("A2A + MCP 混合架构演示")
    print("=" * 60)

    # 后台线程启动服务端
    server_thread = threading.Thread(target=start_server, daemon=True)
    server_thread.start()

    # 等待服务端就绪
    for _ in range(30):
        try:
            async with httpx.AsyncClient() as c:
                r = await c.get(
                    f"{BASE_URL}/.well-known/agent-card.json", timeout=1
                )
                if r.status_code == 200:
                    print(f"[Server] A2A 混合服务已启动: {BASE_URL}")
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
    print("本示例演示了 A2A + MCP 混合架构的教学化业务链路：")
    print("  1. 客户端通过 A2A 协议发送库存查询任务（HTTP/JSON-RPC）")
    print("  2. 服务端 AgentExecutor 优先提取产品 ID，必要时降级生成 SQL")
    print("  3. 服务端在同进程内调用 FastMCP 工具查询数据库（教学简化）")
    print("  4. 服务端将结果封装为 Artifact 通过 A2A 协议返回")


if __name__ == "__main__":
    asyncio.run(main())
