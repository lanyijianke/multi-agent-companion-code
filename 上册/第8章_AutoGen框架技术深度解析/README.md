# 第8章 AutoGen框架技术深度解析 - 配套代码

本目录包含第8章的配套示例代码，展示 AutoGen 对话驱动范式的核心机制。

> **配套代码与书稿的关系**：书稿中的代码片段为概念示例，聚焦于 API 的调用方式与协作结构。本目录下的配套代码在此基础上补充了从根目录 `model_configs.json` 读取配置、环境变量回退、参数化、错误提示等工程化细节，可以直接运行。

## 示例列表

### 01_writer_critic_demo.py
- 对应章节：8.1 节 从双智能体对话开始
- 学习目标：理解 AutoGen 的基础对话模式
- 核心概念：AssistantAgent、终止条件、RoundRobinGroupChat
- 运行方式：
  ```bash
  python 01_writer_critic_demo.py
  ```

### 02_countdown_demo.py
- 对应章节：8.2 节 底层机制最小模型
- 学习目标：理解 Core API 底层机制（Runtime、Topic、Subscription）
- 核心概念：SingleThreadedAgentRuntime、RoutedAgent、message_handler
- 运行方式：
  ```bash
  python 02_countdown_demo.py   # 不需要任何 API Key
  ```

### 03_travel_planning_demo.py
- 对应章节：8.3 节 多智能体群聊团队
- 学习目标：理解多智能体群聊协作模式
- 核心概念：4 个专业智能体、RoundRobin 发言策略、上下文共享
- 运行方式：
  ```bash
  python 03_travel_planning_demo.py "日本" "5"
  ```

## 环境准备

### 依赖安装
```bash
pip install autogen-agentchat autogen-ext autogen-core
```

### 模型配置（二选一）

**方式 1（推荐）：使用项目根目录的 `model_configs.json`**

仓库根目录已提供 `model_configs.json`，支持火山引擎、OpenAI、硅基流动等兼容 OpenAI 协议的服务商。脚本会自动向上查找并读取其中 `volc_engine`（默认）或通过环境变量 `MODEL_PROVIDER` 指定的 provider：

```bash
# 默认使用火山引擎
python 01_writer_critic_demo.py

# 切换到 OpenAI
MODEL_PROVIDER=openai python 01_writer_critic_demo.py
```

**方式 2：使用环境变量**

```bash
export OPENAI_API_KEY="sk-your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # 可选，默认 OpenAI
export OPENAI_MODEL="gpt-4"                            # 可选，默认 gpt-4
python 01_writer_critic_demo.py
```

## 常见问题

### ModuleNotFoundError: No module named 'autogen_agentchat'
解决：`pip install autogen-agentchat autogen-ext`

### 对话无法终止
检查终止条件是否包含 MaxMessageTermination 作为安全机制。

### Token 消耗过高
群聊模式消耗较高，建议：
- 先用小任务测试
- 设置合理的 max_messages
- 精简 system_message
