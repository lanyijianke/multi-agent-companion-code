"""
通用大模型客户端封装

提供统一的模型调用接口，支持多种模型服务商
这是一个独立的工具类项目，可用于任何需要调用大模型的场景

主要特性：
- 统一接口：兼容多种模型服务商
- 智能重试：自动处理临时错误
- 配置灵活：支持环境变量和参数配置
- 扩展性强：易于添加新的模型服务商
- 零依赖：核心功能不依赖外部包
"""

import os
import time
import httpx
from typing import Optional, Union, List, Dict, Any

# 导入环境管理器
from .env_manager import EnvironmentManager


class BaseModelClient:
    """
    通用大模型客户端基类

    定义统一的接口规范，方便扩展到不同的模型服务商
    """

    def __init__(
        self,
        provider: str = "vectorengine", api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2000,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        **kwargs
    ):
        """
        初始化通用客户端

        Args:
            provider: 模型服务商 ('vectorengine', 'volc_engine', 'openai', etc.)
            api_key: API密钥
            base_url: API基础URL
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大token数
            max_retries: 最大重试次数
            retry_delay: 重试延迟秒数
            **kwargs: 其他提供商特定参数
        """
        self.provider = provider
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.config = kwargs

        # 统一的配置获取逻辑
        config = EnvironmentManager.get_model_config(provider)
        self.api_key = api_key or config["api_key"]
        self.base_url = base_url or config["base_url"]
        self.model = model or config.get("model")
        self.embedding_model = config.get("embedding_model")
        self.rerank_model = config.get("rerank_model")

        self.temperature = temperature
        self.max_tokens = max_tokens

        if not self.api_key:
            raise ValueError(f"必须提供API密钥。请在 model_configs.json 中配置 {provider} 的 api_key")

        # 初始化实际的客户端
        self._init_client()



    def _init_client(self):
        """初始化实际的客户端，由子类实现"""
        raise NotImplementedError("子类必须实现 _init_client 方法")

    def call_model(self, *args, **kwargs):
        """统一的模型调用接口"""
        raise NotImplementedError("子类必须实现 call_model 方法")

    def get_embeddings(self, text: Union[str, List[str]], **kwargs) -> List[float]:
        """获取文本嵌入向量（可选实现）"""
        # 默认返回空列表，子类可以选择实现或不实现
        return []


class VolcEngineClient(BaseModelClient):
    """火山引擎客户端封装"""

    def __init__(self, **kwargs):
        # 设置默认提供商为火山引擎
        kwargs.setdefault('provider', 'volc_engine')
        super().__init__(**kwargs)

    def _init_client(self):
        """初始化火山引擎客户端"""
        try:
            # 动态导入，避免硬依赖
            from openai import OpenAI

            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        except ImportError:
            raise ImportError("使用火山引擎需要安装openai包: pip install openai")

    def call_model(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs
    ) -> Union[str, Any, Dict[str, Any]]:
        """调用火山引擎模型，支持工具调用"""
        for attempt in range(self.max_retries):
            try:
                # 构建消息列表
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                if conversation_history:
                    messages.extend(conversation_history)
                if prompt:
                    messages.append({"role": "user", "content": prompt})

                # 构建API调用参数
                api_params = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature or self.temperature,
                    "max_tokens": max_tokens or self.max_tokens,
                    "stream": stream,
                }

                # 添加工具参数
                if tools:
                    api_params["tools"] = tools
                    if tool_choice:
                        api_params["tool_choice"] = tool_choice

                api_params.update(kwargs)

                # 调用API
                response = self.client.chat.completions.create(**api_params)

                if stream:
                    return response

                # 处理工具调用响应
                message = response.choices[0].message
                if hasattr(message, 'tool_calls') and message.tool_calls:
                    return {
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": tc.type,
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments
                                }
                            }
                            for tc in message.tool_calls
                        ]
                    }

                return message.content

            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise e
                print(f"火山引擎API调用失败，重试 {attempt + 1}/{self.max_retries}: {e}")
                time.sleep(self.retry_delay * (attempt + 1))



class SiliconFlowClient(BaseModelClient):
    """硅基流动客户端封装"""

    def __init__(self, **kwargs):
        kwargs.setdefault('provider', 'siliconflow')
        super().__init__(**kwargs)

    def _init_client(self):
        """初始化硅基流动客户端"""
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        except ImportError:
            raise ImportError("使用硅基流动需要安装openai包: pip install openai")

    def call_model(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs
    ) -> Union[str, Any, Dict[str, Any]]:
        """调用硅基流动模型，支持工具调用"""
        for attempt in range(self.max_retries):
            try:
                # 构建消息列表
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                if conversation_history:
                    messages.extend(conversation_history)
                if prompt:
                    messages.append({"role": "user", "content": prompt})

                # 构建API调用参数
                api_params = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature or self.temperature,
                    "max_tokens": max_tokens or self.max_tokens,
                    "stream": stream,
                }

                # 添加工具参数
                if tools:
                    api_params["tools"] = tools
                    if tool_choice:
                        api_params["tool_choice"] = tool_choice

                api_params.update(kwargs)

                # 调用API
                response = self.client.chat.completions.create(**api_params)

                if stream:
                    return response

                # 处理工具调用响应
                message = response.choices[0].message
                if hasattr(message, 'tool_calls') and message.tool_calls:
                    return {
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": tc.type,
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments
                                }
                            }
                            for tc in message.tool_calls
                        ]
                    }

                return message.content

            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise e
                print(f"硅基流动API调用失败，重试 {attempt + 1}/{self.max_retries}: {e}")
                time.sleep(self.retry_delay * (attempt + 1))

    def get_embeddings(self, text: Union[str, List[str]], model: Optional[str] = None, **kwargs) -> List[float]:
        """获取硅基流动文本嵌入向量"""
        embedding_model = model or self.embedding_model or "text-embedding-3-small"

        inp = text if isinstance(text, list) else [text]

        try:
            response = self.client.embeddings.create(
                input=inp,
                model=embedding_model,
                **kwargs
            )
            embeddings = [data.embedding for data in response.data]
            return embeddings[0] if isinstance(text, str) else embeddings
        except Exception as e:
            print(f"⚠️  硅基流动获取嵌入向量失败，使用关键词搜索: {e}")
            return []

    def rerank(self, query: str, documents: List[str], top_k: Optional[int] = None,
               model: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        使用硅基流动重排序模型对文档重新排序

        参数:
            query: 查询文本
            documents: 待排序的文档文本列表
            top_k: 返回前k个结果，None则返回全部
            model: 重排序模型名称

        返回:
            排序结果列表，每项包含 index, relevance_score, document 字段
        """
        rerank_model = model or self.rerank_model or "BAAI/bge-reranker-v2-m3"

        payload = {
            "model": rerank_model,
            "query": query,
            "documents": documents,
        }
        if top_k is not None:
            payload["top_n"] = top_k

        try:
            response = httpx.post(
                f"{self.base_url}/rerank",
                json=payload,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=30.0,
            )
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                results.append({
                    "index": item["index"],
                    "relevance_score": item["relevance_score"],
                    "document": documents[item["index"]]
                })
            return results
        except Exception as e:
            print(f"⚠️  硅基流动重排序失败: {e}")
            return []


class OpenAIClient(BaseModelClient):
    """OpenAI客户端封装"""

    def __init__(self, **kwargs):
        provider = kwargs.get('provider', 'openai')
        kwargs.setdefault('provider', provider)

        # 根据provider设置默认值
        if provider == 'vectorengine':
            provider_config = EnvironmentManager._load_provider_configs().get('vectorengine', {})
        else:
            provider_config = EnvironmentManager._load_provider_configs().get('openai', {})

        super().__init__(**kwargs)



    def _init_client(self):
        """初始化OpenAI客户端"""
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        except ImportError:
            raise ImportError("使用OpenAI需要安装openai包: pip install openai")

    def call_model(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stream: bool = False,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        **kwargs
    ) -> Union[str, Any, Dict[str, Any]]:
        """调用OpenAI模型，支持工具调用"""
        for attempt in range(self.max_retries):
            try:
                # 构建消息列表
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                if conversation_history:
                    messages.extend(conversation_history)
                if prompt:
                    messages.append({"role": "user", "content": prompt})

                # 构建API调用参数
                api_params = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature or self.temperature,
                    "max_tokens": max_tokens or self.max_tokens,
                    "stream": stream,
                }

                # 添加工具参数
                if tools:
                    api_params["tools"] = tools
                    if tool_choice:
                        api_params["tool_choice"] = tool_choice

                api_params.update(kwargs)

                # 调用API
                response = self.client.chat.completions.create(**api_params)

                if stream:
                    return response

                # 处理工具调用响应
                message = response.choices[0].message
                if hasattr(message, 'tool_calls') and message.tool_calls:
                    return {
                        "content": message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": tc.type,
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments
                                }
                            }
                            for tc in message.tool_calls
                        ]
                    }

                return message.content

            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise e
                print(f"OpenAI API调用失败，重试 {attempt + 1}/{self.max_retries}: {e}")
                time.sleep(self.retry_delay * (attempt + 1))








# 全局客户端实例（延迟初始化）
_client = None

def get_client(provider: str = "vectorengine", **kwargs) -> BaseModelClient:
    """
    获取或创建全局客户端实例

    Args:
        provider: 模型服务商 ('vectorengine', 'siliconflow', 'volc_engine', 'openai', etc.)
        **kwargs: 客户端初始化参数

    Returns:
        BaseModelClient: 客户端实例
    """
    global _client
    if _client is None or _client.provider != provider:
        if provider == "siliconflow":
            _client = SiliconFlowClient(**kwargs)
        elif provider == "volc_engine":
            _client = VolcEngineClient(**kwargs)
        elif provider == "openai":
            _client = OpenAIClient(provider=provider, **kwargs)
        elif provider == "vectorengine":
            _client = OpenAIClient(provider=provider, **kwargs)  # VectorEngine兼容OpenAI API
        else:
            raise ValueError(f"不支持的服务商: {provider}")
    return _client

def call_model(
    prompt: str,
    system_prompt: Optional[str] = None,
    provider: str = "vectorengine",    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    stream: bool = False,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[str] = None,
    **kwargs
) -> Union[str, Any, Dict[str, Any]]:
    """
    便捷的模型调用函数，支持多种服务商

    Args:
        prompt: 用户提示词
        system_prompt: 系统提示词
        provider: 模型服务商 ('vectorengine', 'volc_engine', 'openai', etc.)
        model: 模型名称
        temperature: 温度参数
        max_tokens: 最大token数
        stream: 是否流式输出
        **kwargs: 其他参数

    Returns:
        str 或生成器: 模型回复内容

    示例:
        # 使用默认服务商调用
        response = call_model("你好")

        # OpenAI调用
        response = call_model("Hello", provider="openai")

        # Azure OpenAI调用
        response = call_model("Hi", provider="azure")

        # 带系统提示词
        response = call_model("解释什么是AI", system_prompt="用简单语言")

        # 流式调用
        for chunk in call_model("写一首诗", stream=True):
            print(chunk, end="")
    """
    client = get_client(
        provider=provider,
        model=model,
        temperature=temperature,
        **{k: v for k, v in kwargs.items() if k in ['api_key', 'base_url', 'max_retries', 'retry_delay']}
    )

    # 如果指定了不同的模型，需要创建新客户端
    if model and hasattr(client, 'model') and model != client.model:
        new_client = get_client(provider=provider, model=model, temperature=temperature)
        return new_client.call_model(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            stream=stream,
            tools=tools,
            tool_choice=tool_choice,
            **kwargs
        )

    return client.call_model(
        prompt=prompt,
        system_prompt=system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=stream,
        tools=tools,
        tool_choice=tool_choice,
        **kwargs
    )




def get_supported_providers() -> List[str]:
    """获取支持的模型服务商列表"""
    return ["siliconflow", "volc_engine", "openai", "vectorengine"]


def get_available_models(provider: str = "vectorengine") -> Dict[str, Any]:
    """获取指定服务商的可用模型配置

    Args:
        provider: 模型服务商名称

    Returns:
        包含该服务商模型配置的字典（如 model, base_url 等）
    """
    from .env_manager import EnvironmentManager
    return EnvironmentManager.get_model_config(provider)


def create_client(provider: str = "vectorengine", **kwargs) -> BaseModelClient:
    """
    创建指定服务商的客户端实例

    Args:
        provider: 模型服务商
        **kwargs: 客户端初始化参数

    Returns:
        BaseModelClient: 客户端实例

    示例:
        # 创建硅基流动客户端
        client = create_client("siliconflow", model="text-embedding-3-small")

        # 创建火山引擎客户端
        client = create_client("volc_engine", model="doubao-seed-1-6-flash")

        # 创建OpenAI客户端
        client = create_client("openai", model="gpt-4")
    """
    kwargs['provider'] = provider
    if provider == "siliconflow":
        return SiliconFlowClient(**kwargs)
    elif provider == "volc_engine":
        return VolcEngineClient(**kwargs)
    elif provider in ["openai", "vectorengine"]:
        return OpenAIClient(**kwargs)
    else:
        raise ValueError(f"不支持的服务商: {provider}. 支持的提供商: {get_supported_providers()}")

