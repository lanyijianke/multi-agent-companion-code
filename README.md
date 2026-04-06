# 《多智能体协作开发实战》随书代码库

欢迎来到《智能体协作开发实战 - 从设计模式到生产应用》的官方随书代码库。本仓库提供了书中所有案例、实战项目以及框架基础演示的完整可运行代码。

## 目录结构

我们在设计代码库时，严格对应书中的章节结构：

### 🛠️ 工具库 (Tools)

- **`model_tools/`**: **大模型调用工具库** - 统一的模型服务商接口
  - 支持火山引擎、OpenAI、Azure OpenAI等多种服务商
  - 智能重试、错误处理、配置管理
  - `model_client.py`: 核心客户端实现
  - `examples.py`: 详细使用示例
  - `tests/`: 完整的单元测试

### 📚 上册 - 框架技术实践篇

- `上册/第3章_智能体上下文工程/`: **智能体上下文管理** (已集成model_tools)
  - `conflict_resolution_demo.py`: 冲突解决机制演示
  - `retrieval_augmented_generation_demo.py`: RAG检索增强生成
  - `user_memory_management_demo.py`: 用户记忆管理
  - `context_building_demo.py`: 上下文构建
  - `context_compression_demo.py`: 上下文压缩

- `上册/第8章_AutoGen框架技术深度解析/`: 第8章 AutoGen 框架的技术深度解析。
  - `01_基础对话.py`
  - `02_群聊示例.py`

- `上册/第9章_LangGraph框架技术深度解析/`: 第9章 LangGraph 框架的技术深度解析。
  - `01_简单图结构.py`

- `上册/第10章_CrewAI框架技术深度解析/`: 第10章 CrewAI 框架的技术深度解析。
  - `01_营销团队.py`

### 🎯 下册 - 场景案例实战篇

- `下册/第9章_电商客服智能体协作系统案例/`: 第9章 电商客服智能体协作系统案例 (完整项目)。
  - `01_启动客服系统.py`: 主程序入口。
  - `src/database.py`: 数据库模拟层 (SQLite)。
  - `src/tools.py`: 智能体工具定义。

- `下册/第10章_内容创作智能体系统案例/`: 第10章 内容创作智能体系统案例 (模拟流水线)。
  - `01_内容流水线.py`: 基于 CrewAI 的内容生产 Crew。

- `下册/第11章_投资研究智能体系统案例/`: 第11章 投资研究智能体系统案例 (数据分析与决策)。
  - `01_投研系统.py`: 基于 LangGraph 的循环验证与决策系统。

## 快速开始

### 1. 环境准备

建议使用 Python 3.10 或以上版本。

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Mac/Linux
# venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置密钥

在本项目根目录下创建一个 `.env` 文件，填入你的 LLM 密钥（主要支持 OpenAI 协议）：

```text
OPENAI_API_KEY=sk-xxxx
OPENAI_API_BASE=https://api.openai.com/v1  # 可选
```

## "实战者说" (Practitioner's Notes)

本代码库不仅仅是"能跑通"的代码，我们还在关键文件中加入了大量**生产环境注释**。请留意代码中的 `TODO(Production)` 或 `NOTE(Optimization)` 标记，这些代表了从 Demo 到生产环境需要注意的"坑"和优化点。
