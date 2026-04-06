#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON工具类

提供基础的JSON操作功能，包括文件读写、数据验证、格式化输出等。
这是最基础的工具类，用于统一JSON操作的接口和错误处理。

作者：多智能体开发实战书籍
"""

import json
import os
from typing import Any, Dict, List, Optional, Union
from pathlib import Path


class JSONUtils:
    """
    JSON工具类

    提供常用的JSON操作功能，统一错误处理和编码设置。
    """

    @staticmethod
    def load_from_file(file_path: Union[str, Path], encoding: str = 'utf-8') -> Optional[Dict[str, Any]]:
        """
        从文件加载JSON数据

        参数:
            file_path: 文件路径
            encoding: 文件编码，默认为utf-8

        返回:
            解析后的JSON数据，如果文件不存在或解析失败返回None
        """
        try:
            path = Path(file_path)
            if not path.exists():
                return None

            with open(path, 'r', encoding=encoding) as f:
                return json.load(f)

        except (FileNotFoundError, json.JSONDecodeError, IOError) as e:
            print(f"⚠️  JSON文件加载失败 ({file_path}): {e}")
            return None

    @staticmethod
    def save_to_file(data: Any, file_path: Union[str, Path],
                    encoding: str = 'utf-8', indent: int = 2,
                    ensure_ascii: bool = False) -> bool:
        """
        将数据保存为JSON文件

        参数:
            data: 要保存的数据
            file_path: 文件路径
            encoding: 文件编码，默认为utf-8
            indent: 缩进空格数，默认为2
            ensure_ascii: 是否确保ASCII编码，默认为False（支持中文）

        返回:
            保存是否成功的布尔值
        """
        try:
            path = Path(file_path)

            # 确保父目录存在
            path.parent.mkdir(parents=True, exist_ok=True)

            with open(path, 'w', encoding=encoding) as f:
                json.dump(data, f, indent=indent, ensure_ascii=ensure_ascii)

            return True

        except (IOError, TypeError) as e:
            print(f"⚠️  JSON文件保存失败 ({file_path}): {e}")
            return False

    @staticmethod
    def safe_json_loads(json_str: str) -> Optional[Any]:
        """
        安全地解析JSON字符串

        参数:
            json_str: JSON字符串

        返回:
            解析后的数据，如果解析失败返回None
        """
        try:
            return json.loads(json_str)
        except (json.JSONDecodeError, TypeError):
            return None

    @staticmethod
    def extract_json_from_text(text: str) -> Optional[Any]:
        """
        从文本中提取JSON内容

        使用正则表达式从文本中找到JSON块并解析。
        这在处理大模型返回的混合文本时很有用。

        参数:
            text: 包含JSON的文本

        返回:
            提取并解析的JSON数据，如果未找到或解析失败返回None
        """
        import re

        # 查找JSON块的正则表达式
        json_pattern = r'\{.*\}'
        match = re.search(json_pattern, text.strip(), re.DOTALL)

        if match:
            json_str = match.group()
            return JSONUtils.safe_json_loads(json_str)

        return None

    @staticmethod
    def pretty_print(data: Any, indent: int = 2, ensure_ascii: bool = False) -> str:
        """
        美化打印JSON数据

        参数:
            data: 要格式化的数据
            indent: 缩进空格数
            ensure_ascii: 是否确保ASCII编码

        返回:
            格式化后的JSON字符串
        """
        try:
            return json.dumps(data, indent=indent, ensure_ascii=ensure_ascii)
        except (TypeError, ValueError):
            return str(data)

    @staticmethod
    def validate_json_structure(data: Any, required_keys: List[str]) -> bool:
        """
        验证JSON数据结构

        参数:
            data: 要验证的数据
            required_keys: 必需的键列表

        返回:
            数据结构是否有效的布尔值
        """
        if not isinstance(data, dict):
            return False

        return all(key in data for key in required_keys)

    @staticmethod
    def merge_json(base: Dict[str, Any], override: Dict[str, Any],
                  deep_merge: bool = True) -> Dict[str, Any]:
        """
        合并两个JSON对象

        参数:
            base: 基础配置
            override: 覆盖配置
            deep_merge: 是否深度合并字典

        返回:
            合并后的配置
        """
        if not deep_merge:
            return {**base, **override}

        result = base.copy()

        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = JSONUtils.merge_json(result[key], value, deep_merge=True)
            else:
                result[key] = value

        return result

    @staticmethod
    def get_nested_value(data: Dict[str, Any], key_path: str,
                        default: Any = None, separator: str = '.') -> Any:
        """
        获取嵌套字典中的值

        参数:
            data: 数据字典
            key_path: 键路径，如 "user.profile.name"
            default: 默认值
            separator: 路径分隔符

        返回:
            找到的值或默认值
        """
        keys = key_path.split(separator)
        current = data

        try:
            for key in keys:
                current = current[key]
            return current
        except (KeyError, TypeError):
            return default

    @staticmethod
    def set_nested_value(data: Dict[str, Any], key_path: str,
                        value: Any, separator: str = '.') -> bool:
        """
        设置嵌套字典中的值

        参数:
            data: 数据字典
            key_path: 键路径，如 "user.profile.name"
            value: 要设置的值
            separator: 路径分隔符

        返回:
            设置是否成功的布尔值
        """
        keys = key_path.split(separator)
        current = data

        try:
            # 遍历到最后一个键的父级
            for key in keys[:-1]:
                if key not in current or not isinstance(current[key], dict):
                    current[key] = {}
                current = current[key]

            # 设置最终值
            current[keys[-1]] = value
            return True

        except (TypeError, AttributeError):
            return False


# 便捷的全局实例
json_utils = JSONUtils()