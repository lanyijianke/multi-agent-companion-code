#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP 工具集成模块

使用 FastMCP 框架提供真正的 MCP 服务器
"""

import json
import requests
from datetime import datetime
from fastmcp import FastMCP

# 创建 MCP 服务器实例
mcp = FastMCP("book-tools")

# 模拟数据库
_db_records = []


@mcp.tool()
def get_weather(location: str) -> str:
    """查询指定城市的实时天气信息

    Args:
        location: 城市名称，如：北京、上海、深圳
    """
    invalid_locations = {"", "当前城市", "请提供城市名称", "无法确定", "unknown", "your_city"}
    if not location or location.strip().lower() in invalid_locations:
        location = "北京"

    try:
        url = f"https://wttr.in/{location}?format=j1&lang=zh"
        response = requests.get(url, timeout=5)

        if response.status_code == 200:
            data = response.json()
            current = data["current_condition"][0]

            weather_info = {
                "location": location,
                "weather": current["lang_zh"][0]["value"],
                "temp": f"{current['temp_C']}°C",
                "feels_like": f"{current['FeelsLikeC']}°C",
                "humidity": f"{current['humidity']}%",
                "wind": f"{current['windspeedKmph']}km/h"
            }
            return json.dumps(weather_info, ensure_ascii=False)
        else:
            return f"无法获取 {location} 的天气信息"

    except Exception as e:
        return f"天气查询失败: {str(e)}"


@mcp.tool()
def save_to_db(content: str, tag: str = "通用") -> str:
    """将一条记录写入数据库，用于持久化存储诗句、文本等内容

    Args:
        content: 要写入的内容，如诗句文本
        tag: 记录的标签或分类，如'天气诗句'
    """
    record = {
        "id": len(_db_records) + 1,
        "content": content,
        "tag": tag,
        "created_at": datetime.now().isoformat()
    }
    _db_records.append(record)
    return json.dumps({
        "success": True,
        "message": "记录已成功写入数据库",
        "record_id": record["id"],
        "content": content,
        "tag": tag
    }, ensure_ascii=False)


@mcp.tool()
def get_db_records() -> str:
    """查看数据库中的所有记录"""
    return json.dumps(_db_records, ensure_ascii=False, indent=2)


def run_server():
    """启动 MCP 服务器"""
    mcp.run()


if __name__ == "__main__":
    run_server()
