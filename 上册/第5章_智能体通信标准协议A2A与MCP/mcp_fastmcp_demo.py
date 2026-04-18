#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第5章 - 02_MCP协议FastMCP演示

演示如何使用 Anthropic 官方 `FastMCP` 接口构建模型上下文协议 (MCP) 服务器：
- 极简开发：使用装饰器模式快速定义工具和资源
- 资源暴露：演示如何暴露系统日志作为只读资源
- 工具定义：演示如何定义带安全限制的真实命令工具
- 自动服务：展示 FastMCP 如何自动处理 JSON-RPC 和连接管理

验证工具 (MCP Inspector):
- 安装: `npm install -g @modelcontextprotocol/inspector`
- 调试: 在命令行运行 `fastmcp dev mcp_fastmcp_demo.py` 以启动可视化审查界面。

安装依赖: `pip install fastmcp`
运行方式: `python mcp_fastmcp_demo.py` (stdio 模式)
"""

import os
import shutil
import subprocess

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
    """读取最近的系统日志，失败时返回错误信息。"""
    try:
        if shutil.which("log"):
            command = ["log", "show", "--style", "compact", "--last", "1m"]
        elif shutil.which("journalctl"):
            command = ["journalctl", "-n", "50", "--no-pager"]
        elif os.path.exists("/var/log/system.log") and shutil.which("tail"):
            command = ["tail", "-n", "50", "/var/log/system.log"]
        else:
            return "错误：当前系统不支持读取系统日志。"

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode != 0:
            return f"错误：读取系统日志失败（退出码 {result.returncode}）。\n{result.stderr.strip()}"

        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            return "错误：未读取到系统日志内容。"
        return "\n".join(lines[-50:])
    except subprocess.TimeoutExpired:
        return "错误：读取系统日志超时。"

# 3. 定义工具 (Tool)
# 工具是可执行函数，模型可以调用它来执行受控操作
@mcp.tool()
def execute_command(
    command: Annotated[str, Field(description="要执行的系统命令，例如 'echo hello'")],
    safe_mode: Annotated[bool, Field(description="是否开启安全模式，拦截含 ; | > 的危险命令")] = True,
) -> str:
    """执行系统命令，并返回退出码、标准输出和标准错误。"""
    if safe_mode and any(c in command for c in [";", "|", ">", "<", "&", "\n", "`"]):
        return "错误：在安全模式下检测到危险字符。"
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return f"已执行: {command}\n结果: 超时"

    parts = [f"已执行: {command}", f"退出码: {result.returncode}"]
    if result.stdout.strip():
        parts.append("标准输出:")
        parts.append(result.stdout.strip())
    if result.stderr.strip():
        parts.append("标准错误:")
        parts.append(result.stderr.strip())
    if not result.stdout.strip() and not result.stderr.strip():
        parts.append("无输出")
    return "\n".join(parts)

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
