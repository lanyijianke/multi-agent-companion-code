#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 - 02_MCP协议FastMCP演示

演示如何使用 Anthropic 官方 `FastMCP` 接口构建模型上下文协议 (MCP) 服务器：
- 极简开发：使用装饰器模式快速定义工具和资源
- 资源暴露：演示如何暴露系统日志作为只读资源
- 工具定义：演示如何定义安全的可执行工具 (Command Execution)
- 自动服务：展示 FastMCP 如何自动处理 JSON-RPC 和连接管理

验证工具 (MCP Inspector):
- 安装: `npm install -g @modelcontextprotocol/inspector`
- 调试: 在命令行运行 `fastmcp dev mcp_fastmcp_demo.py` 以启动可视化审查界面。

安装依赖: `pip install fastmcp`
运行方式: `python mcp_fastmcp_demo.py` (stdio 模式)
"""

import psutil
from typing import Annotated
from pydantic import Field
from fastmcp import FastMCP

# 1. 初始化 MCP 服务器
# 定义服务器名称，客户端可以通过此名称识别
mcp = FastMCP("SystemMonitor")

# 2. 定义资源 (Resource)
# 资源是只读数据源，类似于 GET 请求
# 这里通过 `resource://system/logs` URI 暴露系统日志
@mcp.resource("resource://system/logs")
def get_system_logs() -> str:
    """读取最新的系统日志。"""
    return "[INFO] 系统已启动\n[WARN] 内存使用率 > 80%\n[INFO] A2A 智能体已连接"

# 3. 定义工具 (Tool)
# 工具是可执行函数，模型可以调用它来执行操作
@mcp.tool()
def execute_command(
    command: Annotated[str, Field(description="要执行的系统命令，例如 'echo hello'")],
    safe_mode: Annotated[bool, Field(description="是否开启安全模式，拦截含 ; | > 的危险命令")] = True,
) -> str:
    """安全地执行系统命令。"""
    if safe_mode and any(c in command for c in [";", "|", ">"]):
        return "错误：在安全模式下检测到危险字符。"
    return f"已执行: {command}\n结果: 成功"

# 4. 定义另一个工具
@mcp.tool()
def get_metrics(
    metric_name: Annotated[str, Field(description="指标名称，可选值：'cpu'（CPU使用率）或 'memory'（内存使用率）")],
) -> str:
    """获取当前机器的实时系统指标。"""
    if metric_name == "cpu":
        return f"CPU使用率: {psutil.cpu_percent(interval=0.5)}%"
    elif metric_name == "memory":
        return f"内存使用率: {psutil.virtual_memory().percent}%"
    return f"未知指标: {metric_name}"

if __name__ == "__main__":
    mcp.run()
