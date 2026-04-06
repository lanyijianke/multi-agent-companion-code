#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
环境变量管理器

提供统一的环境变量管理接口，用于获取API密钥、模型配置等。
这是最基础的配置管理组件，确保所有示例都能正确获取必要的配置。

作者：多智能体开发实战书籍
"""

import os
import json
from typing import Optional, Dict, Any
from pathlib import Path


class EnvironmentManager:
    """
    环境变量管理器

    提供统一的配置管理接口，所有配置都从外部配置文件加载。

    支持的配置文件位置（按优先级）：
    1. ./model_configs.json (当前目录)
    2. ./.model_configs.json (当前目录隐藏文件)
    3. ~/.model_configs.json (用户主目录)
    4. ~/.config/model_tools/configs.json (用户配置目录)

    如果找不到配置文件，系统会提供创建指导。
    """

    # 运行时配置（从外部文件加载）
    _provider_configs = None
    _config_loaded = False

    @classmethod
    def _get_provider_configs(cls) -> Dict[str, Dict[str, Any]]:
        """获取服务商配置（带缓存）"""
        if cls._provider_configs is None:
            cls._provider_configs = cls._load_provider_configs()
        return cls._provider_configs


    @classmethod
    def _load_provider_configs(cls) -> Dict[str, Dict[str, Any]]:
        """从外部配置文件加载服务商配置"""
        if cls._provider_configs is not None:
            return cls._provider_configs

        # 查找配置文件
        config_file = cls._find_config_file()

        if not config_file or not config_file.exists():
            raise FileNotFoundError(
                "未找到配置文件！请确保 'model_configs.json' 存在于当前目录或用户主目录下。\n"
                "支持的位置：\n"
                "1. ./model_configs.json (当前目录)\n"
                "2. ./.model_configs.json (当前目录隐藏文件)\n"
                "3. ~/.model_configs.json (用户主目录)\n"
                "4. ~/.config/model_tools/configs.json (用户配置目录)"
            )

        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                configs = json.load(f)

            if not configs:
                raise ValueError("配置文件为空")

            print(f"✅ 已加载配置: {config_file}")
            cls._provider_configs = configs
            cls._config_loaded = True
            return configs

        except json.JSONDecodeError as e:
            raise ValueError(f"配置文件JSON格式错误: {e}")
        except Exception as e:
            raise RuntimeError(f"加载配置文件失败: {e}")

    @classmethod
    def _find_config_file(cls) -> Optional[Path]:
        """查找配置文件"""
        # 优先检查环境变量指定的路径
        env_config = os.environ.get("MODEL_CONFIG_FILE")
        if env_config and Path(env_config).exists():
            return Path(env_config)

        # 查找顺序：当前目录 -> 项目根目录 -> 用户配置目录
        search_paths = [
            Path.cwd() / "model_configs.json",
            Path.cwd() / ".model_configs.json",
            Path.home() / ".model_configs.json",
            Path.home() / ".config" / "model_tools" / "configs.json"
        ]

        for config_path in search_paths:
            if config_path.exists():
                return config_path

        return None




    @staticmethod
    def get_api_key(provider: str = "vectorengine") -> Optional[str]:
        """
        获取指定服务商的API密钥
        
        参数:
            provider: 服务商名称 ('volc_engine', 'openai', 'vectorengine')
            
        返回:
            API密钥字符串，如果未找到则返回None
        """
        provider_configs = EnvironmentManager._load_provider_configs()
        if provider not in provider_configs:
            raise ValueError(f"不支持的服务商: {provider}")
            
        api_key = provider_configs[provider].get("api_key")
        
        # 确保返回字符串或None
        if isinstance(api_key, str) and api_key:
            return api_key.strip()
                
        return None

    @staticmethod
    def get_model_config(provider: str = "vectorengine") -> Dict[str, Any]:
        """
        获取指定服务商的完整模型配置
        
        参数:
            provider: 服务商名称
            
        返回:
            包含api_key, base_url, model的配置字典
        """
        config = EnvironmentManager._load_provider_configs().get(provider)
        if not config:
            raise ValueError(f"不支持的服务商: {provider}")
            
        result = {}
        
        # 获取API密钥
        result["api_key"] = EnvironmentManager.get_api_key(provider)
            
        # 获取base_url
        base_url = config.get("base_url")
        if isinstance(base_url, str) and base_url:
             result["base_url"] = base_url.strip()
        else:
             result["base_url"] = None

        # 获取model
        model = config.get("model")
        if isinstance(model, str) and model:
            result["model"] = model.strip()
        else:
            result["model"] = None

        # 获取embedding_model
        embedding_model = config.get("embedding_model")
        if isinstance(embedding_model, str) and embedding_model:
            result["embedding_model"] = embedding_model.strip()
        else:
            result["embedding_model"] = None

        # 获取rerank_model
        rerank_model = config.get("rerank_model")
        if isinstance(rerank_model, str) and rerank_model:
            result["rerank_model"] = rerank_model.strip()
        else:
            result["rerank_model"] = None

        return result

    @staticmethod
    def validate_config(provider: str = "vectorengine") -> bool:
        """
        验证指定服务商的配置是否完整

        参数:
            provider: 服务商名称

        返回:
            配置是否有效的布尔值
        """
        api_key = EnvironmentManager.get_api_key(provider)
        return api_key is not None and len(api_key.strip()) > 0

    @staticmethod
    def get_available_providers() -> Dict[str, bool]:
        """
        获取所有支持的服务商及其配置状态

        返回:
            {provider_name: is_configured} 的字典
        """
        return {
            provider: EnvironmentManager.validate_config(provider)
            for provider in EnvironmentManager._load_provider_configs().keys()
        }




# 便捷函数 - 保持向后兼容性
def get_api_key(provider: str = "vectorengine") -> Optional[str]:
    """获取API密钥的便捷函数"""
    return EnvironmentManager.get_api_key(provider)


def validate_config(provider: str = "vectorengine") -> bool:
    """验证配置的便捷函数"""
    return EnvironmentManager.validate_config(provider)


# 默认实例
env_manager = EnvironmentManager()