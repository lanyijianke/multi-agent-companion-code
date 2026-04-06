# 第10章 CrewAI框架技术深度解析 - 配套代码

本目录包含第10章的配套示例代码，展示CrewAI任务驱动范式的核心机制。

## 示例列表

### 01_xiaohongshu_content_demo.py
- 对应章节：10.2节 从最简单的Crew开始
- 学习目标：理解CrewAI的核心抽象（Agent、Task、Crew）
- 核心概念：role/goal/backstory、description/expected_output、Process.sequential
- 运行方式：
  ```bash
  export OPENAI_API_KEY="sk-your-key"
  python 01_xiaohongshu_content_demo.py "人工智能"
  ```

### 02_job_posting_demo/
- 对应章节：10.3节 配置驱动的Job Posting案例
- 学习目标：理解配置驱动架构（YAML配置 + 装饰器模式）
- 核心概念：@CrewBase、@agent、@task、@crew装饰器
- 项目结构：
  ```
  02_job_posting_demo/
  ├── config/
  │   ├── agents.yaml    # 智能体配置
  │   └── tasks.yaml     # 任务配置
  ├── crew.py            # Crew定义
  └── main.py            # 入口文件
  ```
- 运行方式：
  ```bash
  cd 02_job_posting_demo
  export OPENAI_API_KEY="sk-your-key"
  python main.py "Senior Python Developer" "TechCorp Labs"
  ```

### 03_stock_analysis_demo.py
- 对应章节：10.4节 工具调用与股票分析案例
- 学习目标：理解CrewAI的工具调用能力（@tool装饰器、工具绑定、上下文传递）
- 核心概念：自定义工具、tools参数、context显式引用、最小权限原则
- 运行方式：
  ```bash
  export OPENAI_API_KEY="sk-your-key"
  pip install yfinance  # 可选，未安装时自动使用模拟数据
  python 03_stock_analysis_demo.py AAPL
  ```

## 环境准备

### 依赖安装
```bash
pip install crewai crewai-tools langchain-openai
```

### API配置
```bash
export OPENAI_API_KEY="sk-your-key"
export OPENAI_MODEL="gpt-4"  # 可选
```

## 常见问题

### ModuleNotFoundError: No module named 'crewai'
解决：`pip install crewai crewai-tools`

### 输出质量不理想
建议：
- 使用更强大的模型（如gpt-4）
- 优化Agent的backstory，提供更丰富的上下文
- 细化Task的description和expected_output

### 如何获取中间任务的输出？
```python
result = crew.kickoff()
print(task1.output)  # 获取第一个任务的输出
```
