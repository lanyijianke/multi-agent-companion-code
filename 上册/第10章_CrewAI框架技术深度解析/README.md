# 第10章 CrewAI框架技术深度解析 - 配套代码

本目录包含第10章的配套示例代码，展示 CrewAI 任务驱动范式的核心机制。

> **配套代码与书稿的关系**：书稿中的代码片段（如 `llm = ChatOpenAI(model="gpt-4o")`）为概念示例，聚焦于 CrewAI 的 Agent / Task / Crew 结构。配套代码在此基础上改用 `crewai.LLM`，从根目录 `model_configs.json` 读取火山引擎等兼容 OpenAI 协议的服务商配置，并补充了环境变量回退，可以直接运行。

## 示例列表

### 01_xiaohongshu_content_demo.py
- 对应章节：10.1 节 小红书内容创作入门案例
- 学习目标：理解 CrewAI 的核心抽象（Agent、Task、Crew）
- 核心概念：role/goal/backstory、description/expected_output、Process.sequential
- 运行方式：
  ```bash
  python 01_xiaohongshu_content_demo.py "人工智能"
  ```

### 02_job_posting_demo/
- 对应章节：10.2 节 配置驱动职位发布案例
- 学习目标：理解配置驱动架构（YAML 配置 + 装饰器模式）
- 核心概念：@CrewBase、@agent、@task、@crew 装饰器
- 项目结构（与书稿展示的 `crewai create crew` 脚手架保持一致）：
  ```
  02_job_posting_demo/
  └── src/
      └── job_posting_crew/
          ├── __init__.py
          ├── main.py            # 入口文件
          ├── crew.py            # Crew 定义
          ├── _llm.py            # 模型客户端构建（读取 model_configs.json）
          └── config/
              ├── agents.yaml    # 智能体配置
              └── tasks.yaml     # 任务配置
  ```
- 运行方式：
  ```bash
  cd 02_job_posting_demo/src/job_posting_crew
  python main.py "Senior Python Developer" "TechCorp Labs"
  ```

### 03_stock_analysis_demo.py
- 对应章节：10.3 节 工具调用与股票分析案例
- 学习目标：理解 CrewAI 的工具调用能力（@tool 装饰器、工具绑定、上下文传递）
- 核心概念：自定义工具、tools 参数、context 显式引用、最小权限原则
- 运行方式：
  ```bash
  pip install yfinance   # 可选，未安装时自动使用模拟数据
  python 03_stock_analysis_demo.py AAPL
  ```

## 环境准备

### Python 版本
CrewAI 要求 Python **3.10 或更高**。如果项目统一 venv 未达到该版本，可以为本章单独创建 `venv_crewai`（书中章节 2.4 有说明）。

### 依赖安装
```bash
pip install crewai crewai-tools litellm
```

### 模型配置（三个示例都使用）

**方式 1（推荐）：使用项目根目录 `model_configs.json`**

仓库根目录已提供 `model_configs.json`，支持火山引擎、OpenAI 等兼容 OpenAI 协议的服务商。三个示例都会自动向上查找并读取其中 `volc_engine`（默认）或通过环境变量 `MODEL_PROVIDER` 指定的 provider：

```bash
# 默认使用火山引擎
python 01_xiaohongshu_content_demo.py "AI"

# 切换到 OpenAI
MODEL_PROVIDER=openai python 01_xiaohongshu_content_demo.py "AI"
```

**方式 2：使用环境变量**

```bash
export OPENAI_API_KEY="sk-your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # 可选
export OPENAI_MODEL="gpt-4"                            # 可选
```

## 常见问题

### ModuleNotFoundError: No module named 'crewai'
解决：`pip install crewai crewai-tools litellm`。

### ImportError: Fallback to LiteLLM is not available
CrewAI 依赖 `litellm` 做多厂商适配。安装：

```bash
pip install litellm
```

### 输出质量不理想
建议：
- 换用推理能力更强的模型（例如把 `model_configs.json` 里的 `volc_engine.model` 改为 `doubao-seed-1-6-thinking` 等）
- 优化 Agent 的 backstory，提供更丰富的上下文
- 细化 Task 的 description 和 expected_output

### 如何获取中间任务的输出？
```python
result = crew.kickoff()
print(task1.output)   # 获取第一个任务的输出
```
