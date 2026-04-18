#!/usr/bin/env python3
"""
测试 model_client 模块
"""

import pytest
import os
from unittest.mock import Mock, patch, MagicMock

# 添加上级目录到路径
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_tools import (
    BaseModelClient,
    VolcEngineClient,
    OpenAIClient,
    call_model,
    get_client,
    create_client,
    get_supported_providers,
    get_available_models
)


# 配置文件中 volc_engine 的实际默认值
VOLC_ENGINE_MODEL = "doubao-seed-2-0-mini-260215"
VOLC_ENGINE_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
VOLC_ENGINE_API_KEY = "cf4546fe-9200-4bef-8f1f-776d744ea784"

# 配置文件中 vectorengine 的默认值
VECTORENGINE_MODEL = "gpt-5.4"
VECTORENGINE_BASE_URL = "https://api.vectorengine.ai/v1"


@pytest.fixture(autouse=True)
def reset_global_client():
    """避免全局客户端缓存污染测试结果"""
    from model_tools import model_client

    original = model_client._client
    model_client._client = None
    yield
    model_client._client = original


class TestBaseModelClient:
    """测试基础客户端类"""

    @patch('openai.OpenAI')
    def test_init_with_api_key(self, mock_openai):
        """测试使用API密钥初始化"""
        client = VolcEngineClient(api_key="test_key")
        assert client.api_key == "test_key"  # 参数优先于配置
        assert client.provider == "volc_engine"

    @patch('openai.OpenAI')
    def test_init_without_api_key_uses_config(self, mock_openai):
        """测试没有显式API密钥时从配置文件读取"""
        # 不传 api_key，应该从 model_configs.json 读取
        client = VolcEngineClient()
        assert client.api_key == VOLC_ENGINE_API_KEY
        assert client.provider == "volc_engine"

    @patch('openai.OpenAI')
    def test_param_overrides_config(self, mock_openai):
        """测试参数优先于配置文件"""
        client = VolcEngineClient(api_key="param_key")
        assert client.api_key == "param_key"


class TestVolcEngineClient:
    """测试火山引擎客户端"""

    @patch('openai.OpenAI')
    def test_init_default_values(self, mock_openai):
        """测试默认值设置（从配置文件读取）"""
        client = VolcEngineClient(api_key="test_key")
        assert client.model == VOLC_ENGINE_MODEL
        assert client.base_url == VOLC_ENGINE_BASE_URL

    @patch('openai.OpenAI')
    def test_init_custom_values(self, mock_openai):
        """测试自定义参数设置"""
        client = VolcEngineClient(
            api_key="test_key",
            model="doubao-pro-32k",
            base_url="https://custom.volc.com/api/v3",
            temperature=0.7,
            max_tokens=1000
        )
        assert client.model == "doubao-pro-32k"
        assert client.base_url == "https://custom.volc.com/api/v3"
        assert client.temperature == 0.7
        assert client.max_tokens == 1000

    @patch('openai.OpenAI')
    def test_call_model_success(self, mock_openai):
        """测试成功调用模型"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "测试响应"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")
        response = client.call_model("测试提示")

        assert response == "测试响应"
        mock_client.chat.completions.create.assert_called_once()

    @patch('openai.OpenAI')
    def test_call_model_with_system_prompt(self, mock_openai):
        """测试带系统提示的调用"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "智能助手响应"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")
        response = client.call_model("你好", system_prompt="你是一个智能助手")

        assert response == "智能助手响应"
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args[1]['messages']
        assert messages[0]['role'] == 'system'
        assert messages[0]['content'] == '你是一个智能助手'
        assert messages[1]['role'] == 'user'
        assert messages[1]['content'] == '你好'

    @patch('openai.OpenAI')
    def test_call_model_with_history(self, mock_openai):
        """测试带对话历史的调用"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "继续对话"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        history = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"}
        ]
        client = VolcEngineClient(api_key="test_key")
        response = client.call_model("继续聊天", conversation_history=history)

        assert response == "继续对话"
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args[1]['messages']
        assert len(messages) == 3  # history + new message
        assert messages[0] == history[0]
        assert messages[1] == history[1]
        assert messages[2]['content'] == "继续聊天"

    @patch('openai.OpenAI')
    def test_call_model_with_custom_params(self, mock_openai):
        """测试自定义参数调用"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "自定义响应"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")
        response = client.call_model(
            "测试",
            temperature=0.8,
            max_tokens=500
        )

        assert response == "自定义响应"
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args['temperature'] == 0.8
        assert call_args['max_tokens'] == 500

    @patch('openai.OpenAI')
    def test_call_model_stream(self, mock_openai):
        """测试流式响应"""
        mock_client = Mock()
        mock_stream_response = Mock()
        mock_client.chat.completions.create.return_value = mock_stream_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")
        response = client.call_model("测试", stream=True)

        assert response == mock_stream_response
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args['stream'] == True

    @patch('openai.OpenAI')
    def test_call_model_retry_on_failure(self, mock_openai):
        """测试重试机制"""
        mock_client = Mock()
        mock_response_ok = Mock()
        mock_response_ok.choices = [Mock()]
        mock_response_ok.choices[0].message.content = "重试成功"
        mock_response_ok.choices[0].message.tool_calls = None
        # 第一次调用失败，第二次成功
        mock_client.chat.completions.create.side_effect = [
            Exception("网络错误"),
            mock_response_ok
        ]
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key", max_retries=2)
        response = client.call_model("测试")

        assert response == "重试成功"
        assert mock_client.chat.completions.create.call_count == 2

    @patch('openai.OpenAI')
    def test_call_model_max_retries_exceeded(self, mock_openai):
        """测试重试次数耗尽"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("持续失败")
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key", max_retries=2)

        with pytest.raises(Exception, match="持续失败"):
            client.call_model("测试")

        assert mock_client.chat.completions.create.call_count == 2


class TestVectorEngineClient:
    """测试VectorEngine客户端"""

    @patch('openai.OpenAI')
    def test_init_default_values(self, mock_openai):
        """测试VectorEngine默认值设置"""
        client = OpenAIClient(provider="vectorengine", api_key="test_key")
        assert client.provider == "vectorengine"
        assert client.model == VECTORENGINE_MODEL
        assert client.base_url == VECTORENGINE_BASE_URL

    @patch('openai.OpenAI')
    def test_init_custom_values(self, mock_openai):
        """测试VectorEngine自定义参数"""
        client = OpenAIClient(
            provider="vectorengine",
            api_key="test_key",
            model="gemini-pro",
            base_url="https://custom.vectorengine.ai/v1",
            temperature=0.5
        )
        assert client.provider == "vectorengine"
        assert client.model == "gemini-pro"
        assert client.base_url == "https://custom.vectorengine.ai/v1"
        assert client.temperature == 0.5

    @patch('openai.OpenAI')
    def test_call_model_success(self, mock_openai):
        """测试VectorEngine成功调用"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "VectorEngine响应"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = OpenAIClient(provider="vectorengine", api_key="test_key")
        response = client.call_model("测试提示")

        assert response == "VectorEngine响应"
        mock_client.chat.completions.create.assert_called_once()

    @patch('openai.OpenAI')
    def test_call_model_with_vectorengine_specific_params(self, mock_openai):
        """测试VectorEngine特定参数"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Gemini响应"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = OpenAIClient(provider="vectorengine", api_key="test_key")
        response = client.call_model(
            "测试",
            temperature=0.1,
            max_tokens=1024
        )

        assert response == "Gemini响应"
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args['temperature'] == 0.1
        assert call_args['max_tokens'] == 1024

    @patch('openai.OpenAI')
    def test_vectorengine_stream_response(self, mock_openai):
        """测试VectorEngine流式响应"""
        mock_client = Mock()
        mock_stream = Mock()
        mock_client.chat.completions.create.return_value = mock_stream
        mock_openai.return_value = mock_client

        client = OpenAIClient(provider="vectorengine", api_key="test_key")
        response = client.call_model("测试", stream=True)

        assert response == mock_stream
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args['stream'] == True


class TestFactoryFunctions:
    """测试工厂函数"""

    def test_get_supported_providers(self):
        """测试获取支持的服务商"""
        providers = get_supported_providers()
        assert isinstance(providers, list)
        assert "volc_engine" in providers
        assert "openai" in providers
        assert "vectorengine" in providers

    def test_get_available_models(self):
        """测试获取可用模型"""
        models = get_available_models("volc_engine")
        assert isinstance(models, dict)
        assert len(models) > 0

        models = get_available_models("openai")
        assert isinstance(models, dict)

    @patch('openai.OpenAI')
    def test_create_client_volc_engine(self, mock_openai):
        """测试创建火山引擎客户端"""
        client = create_client("volc_engine", api_key="test_key")
        assert isinstance(client, VolcEngineClient)
        assert client.provider == "volc_engine"

    @patch('openai.OpenAI')
    def test_create_client_openai(self, mock_openai):
        """测试创建OpenAI客户端"""
        client = create_client("openai", api_key="test_key")
        assert isinstance(client, OpenAIClient)
        assert client.provider == "openai"

    @patch('openai.OpenAI')
    def test_create_client_vectorengine(self, mock_openai):
        """测试创建VectorEngine客户端"""
        client = create_client("vectorengine", api_key="test_key")
        assert isinstance(client, OpenAIClient)  # VectorEngine使用OpenAI客户端
        assert client.provider == "vectorengine"

    def test_create_client_invalid_provider(self):
        """测试无效服务商"""
        with pytest.raises(ValueError, match="不支持的服务商"):
            create_client("invalid_provider")


class TestConvenienceFunctions:
    """测试便捷函数"""

    @patch('model_tools.model_client.OpenAIClient')
    def test_get_client_default_provider(self, mock_client_class):
        """测试 get_client 默认使用 vectorengine"""
        mock_client = Mock()
        mock_client.provider = "vectorengine"
        mock_client.model = VECTORENGINE_MODEL
        mock_client_class.return_value = mock_client

        client = get_client()

        assert client.provider == "vectorengine"
        mock_client_class.assert_called_once()

    @patch('model_tools.model_client.OpenAIClient')
    def test_call_model_default_provider(self, mock_client_class):
        """测试便捷调用函数默认使用 vectorengine"""
        mock_client = Mock()
        mock_client.call_model.return_value = "响应内容"
        mock_client.provider = "vectorengine"
        mock_client.model = VECTORENGINE_MODEL
        mock_client_class.return_value = mock_client

        response = call_model("测试")
        assert response == "响应内容"

    @patch('model_tools.model_client.VolcEngineClient')
    def test_call_model_volc_engine(self, mock_client_class):
        """测试指定volc_engine调用"""
        mock_client = Mock()
        mock_client.call_model.return_value = "响应内容"
        mock_client.provider = "volc_engine"
        mock_client.model = "test_model"
        mock_client_class.return_value = mock_client

        response = call_model("测试", provider="volc_engine")
        assert response == "响应内容"

    @patch('model_tools.model_client.OpenAIClient')
    def test_call_model_vectorengine(self, mock_client_class):
        """测试VectorEngine便捷调用函数"""
        mock_client = Mock()
        mock_client.call_model.return_value = "VectorEngine响应内容"
        mock_client.provider = "vectorengine"
        mock_client.model = VECTORENGINE_MODEL
        mock_client_class.return_value = mock_client

        response = call_model("测试", provider="vectorengine")
        assert response == "VectorEngine响应内容"

    def test_call_model_invalid_provider(self):
        """测试无效服务商调用"""
        with pytest.raises(ValueError):
            call_model("测试", provider="invalid")


class TestErrorHandling:
    """测试错误处理和异常情况"""

    def test_volc_engine_missing_openai_import(self):
        """测试缺少openai包时的错误"""
        import sys
        original_modules = sys.modules.copy()

        modules_to_remove = [k for k in sys.modules.keys() if k.startswith('openai')]
        for mod in modules_to_remove:
            del sys.modules[mod]

        try:
            with patch.dict('sys.modules', {'openai': None}):
                with pytest.raises(ImportError, match="使用火山引擎需要安装openai包"):
                    VolcEngineClient(api_key="test_key")
        finally:
            sys.modules.update(original_modules)

    def test_openai_client_missing_openai_import(self):
        """测试OpenAI客户端缺少包时的错误"""
        import sys
        original_modules = sys.modules.copy()

        modules_to_remove = [k for k in sys.modules.keys() if k.startswith('openai')]
        for mod in modules_to_remove:
            del sys.modules[mod]

        try:
            with patch.dict('sys.modules', {'openai': None}):
                with pytest.raises(ImportError, match="使用OpenAI需要安装openai包"):
                    OpenAIClient(api_key="test_key")
        finally:
            sys.modules.update(original_modules)

    @patch('openai.OpenAI')
    def test_api_call_network_error(self, mock_openai):
        """测试网络错误情况"""
        mock_client = Mock()
        mock_client.chat.completions.create.side_effect = Exception("网络连接失败")
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key", max_retries=1)

        with pytest.raises(Exception, match="网络连接失败"):
            client.call_model("测试")

    @patch('openai.OpenAI')
    def test_empty_response_handling(self, mock_openai):
        """测试空响应处理"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = ""
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")
        response = client.call_model("测试")

        assert response == ""  # 应该返回空字符串

    @patch('openai.OpenAI')
    def test_malformed_response_handling(self, mock_openai):
        """测试响应格式错误处理"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = []
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")

        with pytest.raises((AttributeError, IndexError)):
            client.call_model("测试")


class TestIntegration:
    """集成测试"""

    @patch('openai.OpenAI')
    def test_end_to_end_volc_engine_flow(self, mock_openai):
        """端到端火山引擎流程测试"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "火山引擎端到端测试成功"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        response = call_model(
            "测试消息",
            provider="volc_engine",
            system_prompt="你是一个助手",
            temperature=0.5,
            max_tokens=100,
            api_key="test_key"
        )

        assert response == "火山引擎端到端测试成功"
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args['temperature'] == 0.5
        assert call_args['max_tokens'] == 100
        messages = call_args['messages']
        assert messages[0]['role'] == 'system'
        assert messages[0]['content'] == '你是一个助手'
        assert messages[1]['role'] == 'user'
        assert messages[1]['content'] == '测试消息'

    @patch('openai.OpenAI')
    def test_end_to_end_vectorengine_flow(self, mock_openai):
        """端到端VectorEngine流程测试"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "VectorEngine端到端测试成功"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        response = call_model(
            "测试消息",
            provider="vectorengine",
            model="gemini-pro",
            temperature=0.1,
            api_key="test_key"
        )

        assert response == "VectorEngine端到端测试成功"
        call_args = mock_client.chat.completions.create.call_args[1]
        assert call_args['model'] == 'gemini-pro'
        assert call_args['temperature'] == 0.1

    def test_provider_config_consistency(self):
        """测试服务商配置一致性"""
        providers = get_supported_providers()
        for provider in providers:
            models = get_available_models(provider)
            assert isinstance(models, dict)
            assert len(models) > 0

            if provider == "volc_engine":
                with patch('openai.OpenAI'):
                    client = create_client(provider, api_key="test_key")
                    assert isinstance(client, VolcEngineClient)
            elif provider in ["openai", "vectorengine"]:
                with patch('openai.OpenAI'):
                    client = create_client(provider, api_key="test_key")
                    assert isinstance(client, OpenAIClient)

    @patch('openai.OpenAI')
    def test_conversation_history_preservation(self, mock_openai):
        """测试对话历史保持"""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "保持历史"
        mock_response.choices[0].message.tool_calls = None
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        client = VolcEngineClient(api_key="test_key")

        history1 = [{"role": "user", "content": "消息1"}]
        response1 = client.call_model("消息2", conversation_history=history1)

        call_args = mock_client.chat.completions.create.call_args[1]
        messages = call_args['messages']
        assert len(messages) == 2  # history + new message
        assert messages[0] == history1[0]
        assert messages[1]['content'] == "消息2"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
