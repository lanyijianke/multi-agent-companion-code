#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP 客户端包装器

使用官方 mcp 库，通过 stdio 协议连接到 MCP 服务器。
在独立的后台线程事件循环中运行，避免与主异步循环冲突。
提供与原 MCPToolManager 兼容的同步接口（get_tool_schemas / execute_tool）。

注意：
- 当前实现采用短连接模式：每次调用工具都会启动新的 stdio 子进程连接服务器，用完即关闭
- 这种设计简化了演示代码结构，适合教学场景
- 生产环境建议改用长连接模式（如 HTTP/SSE 传输），避免频繁启动子进程的开销
"""

import asyncio
import os
import sys
import threading
from typing import Any, Dict, List, Optional

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClientWrapper:
    """MCP 客户端包装器 - 单例，后台线程事件循环，全局共用"""

    _instance: Optional["MCPClientWrapper"] = None
    _lock = threading.Lock()

    def __new__(cls, server_script: Optional[str] = None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self, server_script: Optional[str] = None):
        if self._initialized:
            return

        if server_script is None:
            server_script = os.path.join(os.path.dirname(__file__), "mcp_server.py")

        self.server_script = server_script
        self.tools_cache: Optional[List[Dict[str, Any]]] = None

        # 启动独立的后台事件循环，专门用于 MCP 通信
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

        # 拉取工具列表，验证连接正常
        tools_raw = self._run(self._fetch_tools())
        self._tools_raw = tools_raw
        print(f"[MCP 客户端] 已连接服务器，发现 {len(tools_raw)} 个工具: "
              f"{[t.name for t in tools_raw]}")

        self._initialized = True

    # ------------------------------------------------------------------
    # 后台事件循环管理
    # ------------------------------------------------------------------

    def _run_loop(self):
        """在后台线程中运行事件循环"""
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run(self, coro) -> Any:
        """把协程提交到后台事件循环，同步等待结果"""
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=30)

    # ------------------------------------------------------------------
    # 内部异步方法
    # ------------------------------------------------------------------

    async def _fetch_tools(self):
        """连接服务器并获取工具列表"""
        params = StdioServerParameters(
            command=sys.executable,
            args=[self.server_script],
            env=os.environ.copy(),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return result.tools

    async def _call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """通过 MCP 协议调用工具"""
        params = StdioServerParameters(
            command=sys.executable,
            args=[self.server_script],
            env=os.environ.copy(),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                texts = [
                    item.text
                    for item in result.content
                    if hasattr(item, "text")
                ]
                return "\n".join(texts)

    # ------------------------------------------------------------------
    # 公开同步接口（与原 MCPToolManager 兼容）
    # ------------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """返回 OpenAI function-calling 格式的工具 schema 列表"""
        if self.tools_cache is not None:
            return self.tools_cache

        schemas = []
        for tool in self._tools_raw:
            schemas.append({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    # MCP 用 inputSchema，转成 OpenAI 用的 parameters
                    "parameters": tool.inputSchema if tool.inputSchema else {
                        "type": "object",
                        "properties": {}
                    },
                }
            })

        self.tools_cache = schemas
        return schemas

    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """同步执行工具调用"""
        try:
            return self._run(self._call_tool(tool_name, arguments))
        except Exception as e:
            return f"工具执行失败: {str(e)}"

    def get_db_records(self) -> list:
        """查看数据库中的所有记录（通过 MCP 工具调用）。"""
        try:
            result = self._run(self._call_tool("get_db_records", {}))
            import json
            return json.loads(result) if result else []
        except Exception:
            return []

    def delete_db_record(self, record_id: int) -> dict:
        """删除一条数据库记录并返回工具结果。"""
        try:
            result = self._run(self._call_tool("delete_from_db", {"record_id": record_id}))
            import json
            return json.loads(result) if result else {}
        except Exception:
            return {}
