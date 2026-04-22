# 第9章 LangGraph框架技术深度解析 - 配套代码

本目录包含第9章的配套示例代码，展示 LangGraph 状态图驱动范式的核心机制。

> **配套代码与书稿的关系**：书稿中的代码片段为概念示例，聚焦于 API 的调用方式与图的结构。本目录下的配套代码在此基础上补充了从根目录 `model_configs.json` 读取配置、环境变量回退、工具降级（例如无 Tavily 时使用 mock 搜索）等工程化细节，可以直接运行。

## 示例列表

### 01_simple_graph_demo.py
- 对应章节：9.1 节 从最简单的图开始
- 学习目标：理解 LangGraph 的基本概念（State、Node、Edge）
- 核心概念：StateGraph、add_node、add_edge、compile、invoke
- 运行方式：
  ```bash
  python 01_simple_graph_demo.py   # 不需要 API Key
  ```
- 预期输出：`{'text': 'ab'}`

### 02_agent工具循环.py
- 对应章节：9.2 节 智能体与工具的循环调用
- 学习目标：掌握条件边、循环边、工具调用
- 核心概念：add_conditional_edges、ToolNode、add_messages Reducer
- 运行方式：
  ```bash
  python 02_agent工具循环.py
  ```
- 模型从项目根目录 `model_configs.json` 自动读取（默认使用火山引擎），也可通过环境变量 `OPENAI_API_KEY` 覆盖
- 搜索工具默认使用内置的 **mock_search**（不需要任何外部 API）；如果设置了 `TAVILY_API_KEY` 则自动切换到真实的 Tavily 搜索

### 03_并行子图.py
- 对应章节：9.3 节 并行处理与子图复用
- 学习目标：掌握 Send 动态分发、子图复用、并行处理
- 核心概念：Send、Subgraph、operator.add Reducer
- 运行方式：
  ```bash
  python 03_并行子图.py   # 不需要 API Key
  ```

## 环境准备

### 依赖安装
```bash
pip install langgraph langchain langchain-openai
pip install langchain-community tavily-python   # 仅当希望示例 02 使用真实 Tavily 搜索时需要
```

### 模型配置（仅示例 02 需要）

**方式 1（推荐）：使用项目根目录 `model_configs.json`**

仓库根目录已经提供 `model_configs.json`，支持火山引擎、OpenAI、硅基流动等兼容 OpenAI 协议的服务商。脚本会自动向上查找并读取其中 `volc_engine`（默认）或通过环境变量 `MODEL_PROVIDER` 指定的 provider：

```bash
# 默认使用火山引擎
python 02_agent工具循环.py

# 切换到 OpenAI
MODEL_PROVIDER=openai python 02_agent工具循环.py
```

**方式 2：使用环境变量**

```bash
export OPENAI_API_KEY="sk-your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # 可选
export OPENAI_MODEL="gpt-4"                            # 可选

# 如果需要使用真实的 Tavily 搜索（而不是 mock_search）
export TAVILY_API_KEY="tvly-your-key"

python 02_agent工具循环.py
```

## 常见问题

### 模型不支持 tool_calls（function calling）
示例 02 依赖模型的工具调用能力。如果所用模型不支持 OpenAI 兼容的 `tool_calls` 协议，`agent` 节点将无法发起工具调用，图会直接结束。请确认模型支持 function calling。

### 工具节点一直循环
添加 `recursion_limit` 兜底：

```python
graph.invoke(inputs, config={"recursion_limit": 20})
```

### 状态字段被覆盖
检查 State 定义中是否遗漏了 Reducer，例如消息列表需要使用 `Annotated[Sequence[BaseMessage], add_messages]`。
