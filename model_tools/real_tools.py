#!/usr/bin/env python3
"""
第4章 真实工具实现

本模块为书稿演示提供真正可运行的工具函数，替代硬编码的桩实现。
所有 API 均免费、无需 Key，读者可以直接运行。

工具列表：
1. get_weather()  —— 通过 Open-Meteo API 查询真实天气
2. search_database() —— 通过 SQLite 内存数据库执行真实搜索
"""

import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests


# ============================================================================
# 常见中文城市名 → 英文查询关键词的映射
# ============================================================================

_CITY_ALIASES = {
    "北京": "Beijing", "上海": "Shanghai", "广州": "Guangzhou",
    "深圳": "Shenzhen", "杭州": "Hangzhou", "成都": "Chengdu",
    "武汉": "Wuhan", "南京": "Nanjing", "重庆": "Chongqing",
    "西安": "Xi'an", "天津": "Tianjin", "苏州": "Suzhou",
    "长沙": "Changsha", "郑州": "Zhengzhou", "青岛": "Qingdao",
    "大连": "Dalian", "厦门": "Xiamen", "昆明": "Kunming",
    "哈尔滨": "Harbin", "沈阳": "Shenyang", "济南": "Jinan",
    "福州": "Fuzhou", "合肥": "Hefei", "石家庄": "Shijiazhuang",
    "贵阳": "Guiyang", "南宁": "Nanning", "太原": "Taiyuan",
    "南昌": "Nanchang", "拉萨": "Lhasa", "乌鲁木齐": "Urumqi",
    "香港": "Hong Kong", "台北": "Taipei", "东京": "Tokyo",
    "纽约": "New York", "伦敦": "London", "巴黎": "Paris",
}

# WMO 天气代码 → 中文描述的简化映射
_WMO_CODES = {
    0: "晴天", 1: "大部晴朗", 2: "局部多云", 3: "多云",
    45: "有雾", 48: "冻雾", 51: "小毛毛雨", 53: "中毛毛雨",
    55: "大毛毛雨", 56: "冻毛毛雨", 57: "强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪",
    77: "雪粒", 80: "小阵雨", 81: "中阵雨", 82: "大阵雨",
    85: "小阵雪", 86: "大阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}


# ============================================================================
# 天气工具：Open-Meteo API
# ============================================================================

def _geocode_city(city: str) -> Optional[Dict[str, Any]]:
    """
    通过 Open-Meteo Geocoding API 将城市名转为经纬度。

    支持中文城市名（通过别名映射转为英文后查询），
    也支持直接传入英文城市名。

    Args:
        city: 城市名称（中文或英文）

    Returns:
        {"name": str, "latitude": float, "longitude": float} 或 None
    """
    query = _CITY_ALIASES.get(city, city)

    try:
        resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": query, "count": 1, "language": "zh"},
            timeout=5,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        if results:
            return results[0]
    except Exception as e:
        print(f"⚠️  地理编码失败: {e}")

    return None


def get_weather(city: str) -> Dict[str, Any]:
    """
    查询指定城市的实时天气。

    使用 Open-Meteo 免费 API（https://open-meteo.com/），无需 API Key。

    Args:
        city: 城市名称（支持中文，如"北京""上海""东京"等）

    Returns:
        包含天气信息的字典：
        {
            "city": "北京",
            "latitude": 39.9,
            "longitude": 116.4,
            "temperature": 18.5,
            "condition": "多云",
            "wind_speed": 12.3,
            "timestamp": "2026-03-30T14:00:00"
        }

    Raises:
        ValueError: 城市未找到
    """
    geo = _geocode_city(city)
    if geo is None:
        raise ValueError(f"未找到城市: {city}")

    lat, lon = geo["latitude"], geo["longitude"]
    city_name = geo.get("name", city)

    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=5,
        )
        resp.raise_for_status()
        data = resp.json()["current"]
    except Exception as e:
        raise ValueError(f"天气查询失败: {e}")

    weather_code = data.get("weather_code", 0)
    condition = _WMO_CODES.get(weather_code, f"未知(代码{weather_code})")

    return {
        "city": city_name,
        "latitude": lat,
        "longitude": lon,
        "temperature": f"{data['temperature_2m']}°C",
        "condition": condition,
        "wind_speed": f"{data.get('wind_speed_10m', 0)} km/h",
        "timestamp": datetime.now().isoformat(),
    }


# ============================================================================
# 数据库搜索工具：SQLite 内存数据库
# ============================================================================

_demo_db: Optional[sqlite3.Connection] = None


def _init_demo_db() -> sqlite3.Connection:
    """创建并填充演示用的内存数据库（懒初始化）"""
    global _demo_db

    if _demo_db is not None:
        return _demo_db

    _demo_db = sqlite3.connect(":memory:")
    cur = _demo_db.cursor()

    # 创建员工表
    cur.execute("""
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            role TEXT NOT NULL,
            email TEXT
        )
    """)

    # 创建项目表
    cur.execute("""
        CREATE TABLE projects (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            status TEXT NOT NULL,
            manager TEXT NOT NULL,
            budget REAL
        )
    """)

    # 插入示例数据
    employees = [
        (1, "张伟", "工程部", "高级工程师", "zhangwei@example.com"),
        (2, "李娜", "产品部", "产品经理", "lina@example.com"),
        (3, "王强", "工程部", "前端工程师", "wangqiang@example.com"),
        (4, "刘洋", "设计部", "UI设计师", "liuyang@example.com"),
        (5, "陈静", "工程部", "后端工程师", "chenjing@example.com"),
        (6, "赵敏", "市场部", "市场经理", "zhaomin@example.com"),
        (7, "周杰", "工程部", "全栈工程师", "zhoujie@example.com"),
        (8, "吴芳", "人力资源部", "HR主管", "wufang@example.com"),
    ]
    cur.executemany("INSERT INTO employees VALUES (?,?,?,?,?)", employees)

    projects = [
        (1, "智能客服系统", "进行中", "张伟", 500000),
        (2, "数据分析平台", "已完成", "李娜", 300000),
        (3, "移动端App重构", "进行中", "王强", 200000),
        (4, "品牌官网改版", "规划中", "刘洋", 150000),
        (5, "推荐引擎优化", "已完成", "陈静", 400000),
    ]
    cur.executemany("INSERT INTO projects VALUES (?,?,?,?,?)", projects)

    _demo_db.commit()
    return _demo_db


def search_database(query: str) -> Dict[str, Any]:
    """
    在演示数据库中搜索匹配的记录。

    对 employees 和 projects 两张表执行 SQL LIKE 查询，
    返回所有匹配的记录。

    Args:
        query: 搜索关键词（如"工程部"、"张伟"、"进行中"）

    Returns:
        {
            "query": "工程部",
            "results": [
                {"table": "employees", "id": 1, "name": "张伟", ...},
                ...
            ],
            "count": 3
        }
    """
    db = _init_demo_db()
    cur = db.cursor()

    all_results = []
    like = f"%{query}%"

    # 搜索员工表
    cur.execute(
        "SELECT id, name, department, role, email FROM employees "
        "WHERE name LIKE ? OR department LIKE ? OR role LIKE ? OR email LIKE ?",
        (like, like, like, like),
    )
    for row in cur.fetchall():
        all_results.append({
            "table": "employees",
            "id": row[0], "name": row[1], "department": row[2],
            "role": row[3], "email": row[4],
        })

    # 搜索项目表
    cur.execute(
        "SELECT id, name, status, manager, budget FROM projects "
        "WHERE name LIKE ? OR status LIKE ? OR manager LIKE ?",
        (like, like, like),
    )
    for row in cur.fetchall():
        all_results.append({
            "table": "projects",
            "id": row[0], "name": row[1], "status": row[2],
            "manager": row[3], "budget": row[4],
        })

    return {
        "query": query,
        "results": all_results,
        "count": len(all_results),
    }
