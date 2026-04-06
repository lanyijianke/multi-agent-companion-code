# 第8章 AutoGen框架技术深度解析 - 配套代码

本目录包含第8章的配套示例代码，展示AutoGen对话驱动范式的核心机制。

## 示例列表

### 01_writer_critic_demo.py
- 对应章节：8.1节 从双智能体对话开始
- 学习目标：理解AutoGen的基础对话模式
- 核心概念：AssistantAgent、终止条件、RoundRobinGroupChat
- 运行方式：
  ```bash
  export OPENAI_API_KEY="sk-your-key"
  python 01_writer_critic_demo.py
  ```

### 02_countdown_demo.py
- 对应章节：8.2节 底层机制最小模型
- 学习目标：理解Core API底层机制（Runtime、Topic、Subscription）
- 核心概念：SingleThreadedAgentRuntime、RoutedAgent、message_handler
- 运行方式：
  ```bash
  python 02_countdown_demo.py  # 不需要API Key
  ```

### 03_travel_planning_demo.py
- 对应章节：8.3节 多智能体群聊团队
- 学习目标：理解多智能体群聊协作模式
- 核心概念：4个专业智能体、RoundRobin发言策略、上下文共享
- 运行方式：
  ```bash
  export OPENAI_API_KEY="sk-your-key"
  python 03_travel_planning_demo.py "日本" "5"
  ```

## 环境准备

### 依赖安装
```bash
pip install autogen-agentchat autogen-ext autogen-core
```

### API配置
```bash
export OPENAI_API_KEY="sk-your-key"
export OPENAI_MODEL="gpt-4"  # 可选，默认gpt-4
```

## 常见问题

### ModuleNotFoundError: No module named 'autogen_agentchat'
解决：`pip install autogen-agentchat autogen-ext`

### 对话无法终止
检查终止条件是否包含MaxMessageTermination作为安全机制。

### Token消耗过高
群聊模式消耗较高，建议：
- 先用小任务测试
- 设置合理的max_messages
- 简化system_message
