#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP 服务器启动脚本

用于独立启动 MCP 服务器进程
"""

import sys
import os

# 添加 model_tools 到路径
sys.path.insert(0, os.path.dirname(__file__))

from model_tools.mcp_server import run_server

if __name__ == "__main__":
    print("启动 MCP 服务器...")
    run_server()
