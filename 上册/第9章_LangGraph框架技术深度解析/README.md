# 第9章 LangGraph框架技术深度解析 - 配套代码

本目录包含第9章的配套示例代码，展示LangGraph状态图驱动范式的核心机制。

## 示例列表

### 01_simple_graph_demo.py
- 对应章节：9.2节 从最简单的图开始
- 学习目标：理解LangGraph的基本概念（State、Node、Edge）
- 核心概念：StateGraph、add_node、add_edge、compile、invoke
- 运行方式：
  ```bash
  python 01_simple_graph_demo.py  # 不需要API Key
  ```
- 预期输出：`{'text': 'ab'}`

### 02_agent工具循环.py
- 对应章节：9.3节 Agent与工具的循环调用
- 学习目标：掌握条件边、循环边、工具调用
- 核心概念：add_conditional_edges、ToolNode、add_messages Reducer
- 运行方式：
  ```bash
  export OPENAI_API_KEY="sk-your-key"
  export TAVILY_API_KEY="tvly-your-key"  # 从tavily.com获取
  python 02_agent工具循环.py
  ```

### 03_并行子图.py
- 对应章节：9.4节 并行处理与子图复用
- 学习目标：掌握Send动态分发、子图复用、并行处理
- 核心概念：Send、Subgraph、operator.add Reducer
- 运行方式：
  ```bash
  python 03_并行子图.py  # 不需要API Key
  ```

## 环境准备

### 依赖安装
```bash
pip install langgraph langchain langchain-openai
pip install langchain-community tavily-python  # 示例02需要
```

### API配置
```bash
export OPENAI_API_KEY="sk-your-key"
export TAVILY_API_KEY="tvly-your-key"  # 示例02需要
```

## 常见问题

### ModuleNotFoundError: No module named 'langgraph'
解决：`pip install langgraph`

### RecursionError: maximum recursion depth exceeded
解决：在编译图时设置`recursion_limit`：
```python
graph = workflow.compile(recursion_limit=20)
```

### 状态字段被覆盖
解决：使用Reducer（如add_messages）或手动合并状态。
