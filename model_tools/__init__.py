"""
AI Model Tools - 大模型工具库

这是一个统一的大模型调用工具库，支持多种模型服务商：
- 火山引擎 (Volc Engine)
- OpenAI

- 更多服务商持续添加中...

核心特性：
- 统一的调用接口
- 智能重试和错误处理
- 灵活的配置管理（集成 common.env_manager）
- 易于扩展新的服务商

依赖关系：
- 可选依赖 common 模块以获得统一的配置管理
- 如果没有 common 模块，将使用内置配置（向后兼容）

快速开始：
    from model_tools import call_model

    # 使用默认服务商调用
    response = call_model("你好")

    # OpenAI调用
    response = call_model("Hello", provider="openai")
"""

from .model_client import (
    BaseModelClient,
    VolcEngineClient,
    OpenAIClient,
    call_model,
    get_client,
    create_client,
    get_supported_providers,
    get_available_models
)

# 导入通用组件
from .agent_response import AgentResponse, AgentResponseType, create_agent_response
from .env_manager import EnvironmentManager, get_api_key, validate_config, env_manager
from .json_utils import JSONUtils, json_utils

__version__ = "1.0.0"
__author__ = "多智能体开发实战书籍"

__all__ = [
    # 模型客户端类
    "BaseModelClient",
    "VolcEngineClient",
    "OpenAIClient",


    # 模型调用便捷函数
    "call_model",
    "get_client",
    "create_client",

    "get_supported_providers",
    "get_available_models",

    # 通用基础组件
    "AgentResponse",
    "AgentResponseType",
    "create_agent_response",
    "EnvironmentManager",
    "get_api_key",
    "validate_config",
    "env_manager",
    "JSONUtils",
    "json_utils",
]