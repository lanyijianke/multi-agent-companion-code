#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 - 02_MCP协议FastMCP客户端演示

演示大模型如何驱动 MCP 工具调用：
- 使用 FastMCP Client 连接服务器
- 通过 list_tools() 动态发现服务器上注册的工具，无需手写工具定义
- 大模型理解用户自然语言，自主决定调用哪个工具、传什么参数
- 通过 MCP 协议执行工具，大模型整合结果生成回答
"""

import asyncio
import sys
import os
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_root = os.path.dirname(os.path.dirname(current_dir))
if companion_code_root not in sys.path:
    sys.path.insert(0, companion_code_root)

from fastmcp import Client
from model_tools.model_client import create_client


async def ask(client, llm, llm_tools, user_question: str):
    """用一次 MCP 会话处理单个用户问题。"""

    # Step 1：大模型根据用户问题和工具列表，决定调用哪个工具、传什么参数
    response = llm.call_model(
        prompt=user_question,
        system_prompt="你是系统监控助手，请根据用户问题选择合适的工具。",
        tools=llm_tools,
        tool_choice="auto",
    )

    # Step 2：通过 MCP 协议执行大模型选择的工具
    tool_results = []
    if isinstance(response, dict) and response.get("tool_calls"):
        for tc in response["tool_calls"]:
            tool_name = tc["function"]["name"]
            tool_args = json.loads(tc["function"]["arguments"])
            print(f"[MCP] 调用工具: {tool_name}，参数: {tool_args}")
            mcp_result = await client.call_tool(tool_name, tool_args)
            result_text = mcp_result.content[0].text if mcp_result.content else ""
            print(f"[MCP] 工具返回: {result_text}")
            tool_results.append(f"{tool_name} 返回: {result_text}")
    else:
        print(f"助手: {response}")
        return

    # Step 3：大模型整合工具结果，生成自然语言回答
    final = llm.call_model(
        prompt=f"用户问题：{user_question}\n\n工具结果：\n" + "\n".join(tool_results),
        system_prompt="请根据工具结果简洁回答用户。",
    )
    print(f"\n用户: {user_question}")
    print(f"助手: {final}\n")


async def run(questions: list[str]):
    server_path = os.path.join(current_dir, "mcp_fastmcp_demo.py")

    # 一次连接，复用同一个 MCP 服务器处理所有问题
    async with Client(server_path) as client:

        # 动态发现服务器上注册的所有工具，转为 LLM 的 function calling 格式
        tools = await client.list_tools()
        llm_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                }
            }
            for t in tools
        ]

        llm = create_client()

        for q in questions:
            await ask(client, llm, llm_tools, q)


if __name__ == "__main__":
    questions = [
        "现在 CPU 使用率是多少？",
        "帮我执行一下 echo hello 命令",
        "内存和 CPU 的使用情况怎么样？",
    ]
    asyncio.run(run(questions))
