# AI Model Tools - 大模型工具库

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

一个统一的大模型调用工具库，支持多种模型服务商，提供简洁易用的API接口。

## ✨ 特性

### 🤖 大模型调用
- **🔄 统一接口**: 支持火山引擎、OpenAI、Azure OpenAI等多种服务商
- **🔁 智能重试**: 自动处理临时错误，提高调用成功率
- **⚙️ 配置灵活**: 支持通过 JSON 配置文件管理所有模型参数
- **🚀 易于扩展**: 模块化设计，轻松添加新的模型服务商

### 🏗️ 基础组件
- **📋 AgentResponse**: 标准化的智能体响应数据结构
- **🔧 EnvironmentManager**: 统一的环境变量和配置管理
- **📄 JSONUtils**: JSON操作工具类（文件读写、数据验证等）

### 🛠️ 开发工具
- **📦 零硬依赖**: 核心功能不依赖外部包，按需安装
- **🛡️ 类型安全**: 完整的类型提示，支持IDE智能提示
- **🔍 数据验证**: 自动配置检查和错误处理

## 📦 安装

```bash
# 克隆项目
git clone <repository-url>
cd ai-model-tools

# 安装依赖
pip install -r requirements.txt

# 或仅安装核心依赖
pip install openai
```

## 🚀 快速开始

### 基本使用

```python
from model_tools import call_model

# 使用默认服务商调用
response = call_model("你好，请介绍一下人工智能")
print(response)

# 指定服务商调用
response = call_model("Hello, please introduce artificial intelligence", provider="openai")
print(response)
```

### 高级配置

```python
from model_tools import create_client

# 创建自定义客户端（使用默认服务商）
client = create_client(
    model="doubao-seed-1-6-flash",
    temperature=0.7,
    max_tokens=1000
)

# 使用客户端
response = client.call_model(
    prompt="写一首关于春天的诗",
    system_prompt="你是一个诗人，请用优雅的语言创作"
)
```

### 流式输出

```python
from model_tools import call_model

# 流式调用
for chunk in call_model("写一个短故事", stream=True):
    print(chunk, end="", flush=True)
print()  # 换行
```

### 基础组件使用

```python
from model_tools import AgentResponse, EnvironmentManager, JSONUtils, validate_config

# 1. 配置验证
# 1. 配置验证
if not validate_config("volc_engine"):
    print("请在 model_configs.json 中配置火山引擎信息")
    exit(1)

# 2. 创建标准响应
response = AgentResponse(
    agent_id="story_writer",
    content="这是一个美丽的童话故事...",
    confidence=0.92,
    metadata={"genre": "fairy_tale", "word_count": 500}
)

# 3. 数据持久化
JSONUtils.save_to_file({
    "story": response.content,
    "metadata": response.metadata
}, "story_output.json")

# 4. 配置管理
config = EnvironmentManager.get_model_config("volc_engine")
print(f"当前模型: {config['model']}")
```

## 🔧 配置

### 配置文件配置（推荐）

项目根目录下包含一个 `model_configs.json` 文件，请直接在此文件中填入你的 API 配置：

```json
{
  "volc_engine": {
    "api_key": "your-api-key",
    "base_url": "https://ark.cn-beijing.volces.com/api/v3",
    "model": "doubao-seed-1-6-flash"
  },
  "openai": {
    "api_key": "your-openai-key",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-4"
  }
}
```

### 代码中配置

```python
from model_tools import call_model

# 直接在代码中指定参数（覆盖默认配置）
response = call_model(
    prompt="你好",
    provider="openai",
    api_key="your-api-key",
    model="doubao-seed-1-6-flash",
    temperature=0.7
)
```

## 📋 支持的服务商

| 服务商 | 状态 | 文档 | 特性 |
|--------|------|------|------|
| 🔥 火山引擎 | ✅ 完整支持 | [文档](https://www.volcengine.com/docs/82379) | 豆包系列模型，高性价比 |
| 🤖 OpenAI | ✅ 完整支持 | [文档](https://platform.openai.com/docs) | GPT系列模型，业界标准 |
| ☁️ Azure OpenAI | ✅ 完整支持 | [文档](https://learn.microsoft.com/azure/ai-services/openai/) | 企业级部署方案 |
| 🧠 Claude/Anthropic | 🚧 预留接口 | 即将支持 | 推理能力强 |

## 🎯 API 参考

### call_model()

便捷的模型调用函数

```python
def call_model(
    prompt: str,
    system_prompt: Optional[str] = None,
    provider: str = "volc_engine",
    model: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    stream: bool = False,
    **kwargs
) -> Union[str, Any]:
```

**参数:**
- `prompt` (str): 用户提示词
- `system_prompt` (Optional[str]): 系统提示词
- `provider` (str): 模型服务商，默认为 "volc_engine"
- `model` (Optional[str]): 模型名称
- `temperature` (float): 温度参数，控制随机性
- `max_tokens` (Optional[int]): 最大输出token数
- `stream` (bool): 是否使用流式输出
- `**kwargs`: 其他服务商特定参数

**返回值:**
- `str`: 非流式模式的回复内容
- `Generator`: 流式模式的回复生成器

### create_client()

创建客户端实例

```python
def create_client(provider: str = "volc_engine", **kwargs) -> BaseModelClient:
```

**参数:**
- `provider` (str): 模型服务商
- `**kwargs`: 客户端初始化参数

**返回值:**
- `BaseModelClient`: 客户端实例



### AgentResponse 类

标准化的智能体响应数据结构。

```python
from model_tools import AgentResponse, create_agent_response

# 基本创建
response = AgentResponse(
    agent_id="agent_001",
    content="响应内容",
    confidence=0.85,
    metadata={"source": "model"}
)

# 便捷工厂函数
response = create_agent_response(
    agent_id="agent_002",
    content="内容",
    confidence=0.9,
    authority_level=3
)

# 属性访问
print(response.authority_level)  # 3
print(response.content)          # 内容
```

**参数:**
- `agent_id` (str): 智能体唯一标识
- `content` (Any): 响应内容
- `confidence` (float): 置信度 (0.0-1.0)
- `timestamp` (float): 时间戳
- `metadata` (Dict): 扩展元数据

### EnvironmentManager 类

统一的环境变量和配置管理器。

```python
from model_tools import EnvironmentManager, validate_config, get_api_key

# 验证配置
is_valid = validate_config("volc_engine")

# 获取API密钥
api_key = get_api_key("volc_engine")

# 获取完整配置
config = EnvironmentManager.get_model_config("volc_engine")
print(f"模型: {config['model']}")


```

**主要方法:**
- `get_api_key(provider)`: 获取API密钥
- `get_model_config(provider)`: 获取完整配置
- `validate_config(provider)`: 验证配置有效性
- `validate_config(provider)`: 验证配置有效性

### JSONUtils 类

JSON操作工具类。

```python
from model_tools import JSONUtils

# 文件操作
data = {"key": "value"}
JSONUtils.save_to_file(data, "config.json")
loaded = JSONUtils.load_from_file("config.json")

# 文本中提取JSON
text = '结果: {"status": "success"}'
json_data = JSONUtils.extract_json_from_text(text)

# 数据验证
is_valid = JSONUtils.validate_json_structure(data, ["key"])

# 格式化输出
pretty = JSONUtils.pretty_print(data)
```

**主要方法:**
- `save_to_file(data, path)`: 保存到文件
- `load_from_file(path)`: 从文件加载
- `extract_json_from_text(text)`: 从文本提取JSON
- `pretty_print(data)`: 美化打印
- `validate_json_structure(data, keys)`: 结构验证

## 🏗️ 架构设计

```
model_tools/
├── __init__.py          # 包入口，导出所有接口
├── model_client.py      # 核心模型客户端实现
├── agent_response.py    # 智能体响应数据结构
├── env_manager.py       # 环境变量管理器
├── json_utils.py        # JSON操作工具类
├── examples.py          # 使用示例
├── requirements.txt     # 依赖包列表
├── tests/              # 测试文件
└── README.md           # 项目文档

核心组件层次:
├── 大模型调用
│   └── BaseModelClient (抽象基类)
│       ├── VolcEngineClient (火山引擎实现)
│       ├── OpenAIClient (OpenAI实现)
│       └── AzureOpenAIClient (Azure实现)
├── 基础组件
│   ├── AgentResponse (响应数据结构)
│   ├── EnvironmentManager (配置管理)
│   └── JSONUtils (数据处理)
└── 便捷接口
    ├── call_model() (统一调用)
    ├── get_client() (客户端工厂)
    └── validate_config() (配置验证)
```

## 🔌 扩展新服务商

只需3步即可添加新的模型服务商：

1. **继承基类**:
```python
from model_tools import BaseModelClient

class NewProviderClient(BaseModelClient):
    def __init__(self, **kwargs):
        kwargs.setdefault('provider', 'new_provider')
        super().__init__(**kwargs)

    def _init_client(self):
        # 初始化具体客户端
        pass

    def call_model(self, prompt, **kwargs):
        # 实现调用逻辑
        pass
```

2. **配置环境变量映射**:
```python
def _get_env_keys(self, key_type: str) -> List[str]:
    return {
        "api_key": ["NEW_PROVIDER_API_KEY"],
        "base_url": ["NEW_PROVIDER_BASE_URL"],
        "model": ["NEW_PROVIDER_MODEL"]
    }.get(key_type, [])
```

3. **注册到工厂函数**:
```python
# 在 __init__.py 中添加
def create_client(provider: str, **kwargs):
    if provider == "new_provider":
        return NewProviderClient(**kwargs)
```

## 🧪 测试

```bash
# 运行基本测试
python -m pytest tests/

# 或运行示例
python model_client.py
```

## 📊 性能和成本

### 费用优化建议

1. **选择合适模型**: 根据任务复杂度选择最经济的模型
2. **控制输出长度**: 设置合理的 `max_tokens` 限制
3. **调整温度参数**: `temperature=0.0` 减少随机性，降低费用
4. **缓存结果**: 对重复查询使用缓存机制

### 性能监控

```python
import time
from model_tools import call_model

start_time = time.time()
response = call_model("分析这段文本的情感")
end_time = time.time()

print(f"响应时间: {end_time - start_time:.2f}秒")
print(f"Token数估算: {len(response) * 0.3:.0f} tokens")  # 粗略估算
```

## 🤝 贡献

欢迎贡献代码！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📝 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 📞 联系我们

- 项目主页: [GitHub Repository]
- 问题反馈: [Issues]
- 邮箱: [contact@example.com]

## 🙏 致谢

- [火山引擎](https://www.volcengine.com/) - 提供强大的AI模型服务
- [OpenAI](https://openai.com/) - 开源的API接口标准
- [Azure](https://azure.microsoft.com/) - 企业级AI解决方案

---

**多智能体开发实战书籍配套工具**