#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MCP 工具集成模块

使用 FastMCP 框架提供真正的 MCP 服务器
"""

import json
import os
import sqlite3
import requests
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from fastmcp import FastMCP

# 创建 MCP 服务器实例
mcp = FastMCP("book-tools")

DB_ENV_VAR = "BOOK_MCP_SQLITE_PATH"
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "下册"
    / "第3章_规划-执行-验证模式"
    / "pev_demo.db"
)
CREATE_RECORDS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content TEXT NOT NULL,
    tag TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def get_db_path() -> Path:
    """获取 SQLite 数据库文件路径。"""
    configured_path = os.environ.get(DB_ENV_VAR)
    path = Path(configured_path).expanduser() if configured_path else DEFAULT_DB_PATH
    return path.resolve()


def _connect_db() -> sqlite3.Connection:
    """连接 SQLite 并确保表结构存在。"""
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(CREATE_RECORDS_TABLE_SQL)
    conn.commit()
    return conn


def get_db_record_data(record_id: int) -> Optional[Dict]:
    """按 ID 读取单条记录。"""
    with _connect_db() as conn:
        row = conn.execute(
            "SELECT id, content, tag, created_at FROM records WHERE id = ?",
            (record_id,),
        ).fetchone()
    return dict(row) if row else None


def get_db_records_data() -> List[Dict]:
    """读取全部记录。"""
    with _connect_db() as conn:
        rows = conn.execute(
            "SELECT id, content, tag, created_at FROM records ORDER BY id ASC"
        ).fetchall()
    return [dict(row) for row in rows]


def delete_db_record_data(record_id: int) -> bool:
    """按 ID 删除单条记录。"""
    with _connect_db() as conn:
        cursor = conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
        conn.commit()
    return cursor.rowcount > 0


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
            response.encoding = response.apparent_encoding or response.encoding or "utf-8"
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
    created_at = datetime.now().isoformat()
    with _connect_db() as conn:
        cursor = conn.execute(
            "INSERT INTO records (content, tag, created_at) VALUES (?, ?, ?)",
            (content, tag, created_at),
        )
        conn.commit()
        record_id = cursor.lastrowid

    return json.dumps({
        "success": True,
        "message": "记录已成功写入数据库",
        "record_id": record_id,
        "content": content,
        "tag": tag,
        "created_at": created_at,
    }, ensure_ascii=False)


@mcp.tool()
def get_db_records() -> str:
    """查看数据库中的所有记录"""
    return json.dumps(get_db_records_data(), ensure_ascii=False, indent=2)


@mcp.tool()
def delete_from_db(record_id: int) -> str:
    """按记录 ID 删除数据库中的一条记录。"""
    deleted = delete_db_record_data(record_id)
    return json.dumps({
        "success": deleted,
        "record_id": record_id,
        "deleted": deleted,
        "message": "记录已删除" if deleted else "未找到对应记录",
    }, ensure_ascii=False)


def run_server():
    """启动 MCP 服务器"""
    mcp.run()


if __name__ == "__main__":
    run_server()
