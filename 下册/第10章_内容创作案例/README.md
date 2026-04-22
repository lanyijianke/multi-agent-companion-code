# 第10章 内容创作智能体协作系统

本目录包含《多智能体协同开发实战》第10章的配套代码，展示如何使用 CrewAI 构建生产级的内容创作系统。

> **配套代码与书稿的关系**：书稿中的代码片段（如 `llm = ChatOpenAI(model=settings.llm.model, ...)`）为概念示例，聚焦于五个 Agent 的角色分工与任务编排。配套代码将 Agent 使用的 LLM 统一收敛到 `config.py` 的 `create_llm()` helper——CrewAI 1.8+ 会在内部用 LiteLLM 重新包装 llm 参数，必须使用 `crewai.LLM(model="openai/...", base_url=..., api_key=...)` 才能正确路由到火山引擎等兼容 OpenAI 协议的服务商。

## 核心特性

- **任务驱动协作**：5个专业 Agent 协作完成从研究到发布的完整流程
- **内容护栏**：输入过滤 + 输出自检，确保内容安全
- **零配置运行**：内置模拟数据，无需 API Key 即可体验
- **生产级实现**：完整的六角色 Crew，展示 CrewAI 最佳实践

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 配置大模型（在项目根目录创建 model_configs.json）
# 参考 model_configs.example.json
```

### 2. 运行示例

```bash
# CrewAI 完整六角色示例（生产级）
python examples/crewai_full.py

# 完整系统（交互模式）
python main.py

# 完整系统（指定主题）
python main.py --topic "人工智能发展趋势"

# 演示模式
python main.py --demo
```

## 项目结构

```
第10章_内容创作案例/
├── README.md                 # 本文件
├── requirements.txt          # 依赖列表
├── config.py                 # 配置管理
├── crew.py                   # Crew 组装与执行
├── main.py                   # 命令行入口
│
├── agents/                   # Agent 定义
│   ├── __init__.py
│   ├── researcher.py         # 研究员
│   ├── writer.py             # 撰稿人
│   ├── editor.py             # 编辑
│   ├── seo_specialist.py     # SEO专家
│   └── fact_checker.py       # 事实核查员
│
├── tasks/                    # Task 定义
│   ├── __init__.py
│   └── content_tasks.py      # 6个核心任务
│
├── tools/                    # 工具实现
│   ├── __init__.py
│   └── search_tools.py       # 搜索工具（支持模拟模式）
│
├── guardrails/               # 内容护栏 ★ 新增
│   ├── __init__.py
│   ├── input_guard.py        # 输入护栏
│   └── output_guard.py       # 输出护栏
│
├── examples/                 # 示例代码
│   ├── __init__.py
│   └── crewai_full.py          # 完整六角色生产级示例
│
├── utils/                    # 工具类
│   ├── __init__.py
│   ├── cost_tracker.py       # 成本追踪
│   ├── metrics_collector.py  # 指标收集
│   └── model_factory.py      # 模型工厂
│
└── output/                   # 生成内容输出目录
```

## 核心概念

### Agent（智能体）

| 角色 | 职责 | Temperature |
|------|------|-------------|
| 研究员 | 资料收集与整理 | 0.3（准确性） |
| 撰稿人 | 内容创作 | 0.7（创造性） |
| 编辑 | 质量审核 | 0.3（严谨性） |
| SEO专家 | 搜索优化 | 0.5（平衡） |
| 事实核查员 | 真实性验证 | 0.3（准确性） |

### Task（任务）流程

```
研究任务 → 写作任务 → [编辑任务 | SEO任务 | 核查任务] → 修改任务
    │                        │                            │
    └── context ─────────────┴──────── context ───────────┘
```

### 护栏机制

**输入护栏**（创作前检查）：
- 敏感话题检测
- 竞品关键词过滤
- 恶意输入拦截

**输出护栏**（创作后检查）：
- 虚假承诺检测
- 版权风险评估
- 内容质量评分
- 大模型自检（可选）

## 示例说明

### 完整六角色生产级示例

**目的**：展示真实项目中 CrewAI 的完整实现

**核心代码**：
```python
# 创建 Agents
researcher = create_researcher_agent()
writer = create_writer_agent()
editor = create_editor_agent()
seo_specialist = create_seo_agent()
fact_checker = create_fact_checker_agent()

# 创建 Tasks（通过 context 参数建立依赖关系）
research_task = create_research_task(researcher, topic_info)
write_task = create_write_task(writer, topic_info, context=[research_task])
edit_task = create_edit_task(editor, context=[write_task])

# 组装 Crew
crew = Crew(
    agents=[researcher, writer, editor, seo_specialist, fact_checker],
    tasks=[research_task, write_task, edit_task, seo_task, fact_check_task, revise_task],
    process=Process.sequential
)
result = crew.kickoff()
```

**学习要点**：
- Agent 定义"谁"（角色、目标、背景故事、工具）
- Task 定义"做什么"（描述、期望输出、依赖上下文）
- `context=[前序任务]` 实现自动上下文传递
- Crew 负责编排和执行

**包含特性**：
- 5个专业 Agent（研究员、撰稿人、编辑、SEO专家、事实核查员）
- 6个任务（研究、写作、编辑审核、SEO优化、事实核查、修改优化）
- 输入/输出护栏（敏感内容过滤、质量检查）

## 配置说明

### 大模型配置（model_configs.json）

```json
{
  "volc_engine": {
    "api_key": "your-api-key",
    "base_url": "https://your-endpoint",
    "model": "your-model-name"
  }
}
```

### 搜索 API（可选）

默认使用模拟数据，如需真实搜索：

```bash
export BRAVE_API_KEY=your-brave-api-key
```

## 最佳实践

### Agent 设计原则

1. **单一职责**：每个 Agent 专注一项核心能力
2. **明确目标**：`goal` 要具体、可衡量
3. **丰富背景**：`backstory` 影响 Agent 行为方式
4. **适度工具**：只配备完成任务所需的工具

### Task 设计原则

1. **详细描述**：提供完整的上下文和要求
2. **明确输出**：`expected_output` 定义清晰交付物
3. **正确依赖**：使用 `context` 建立任务链
4. **强调关键**：使用"重要"/"要求"标注必须执行的内容

### 常见问题

**Q: 如何调整 Agent 的行为？**
A: 修改 `backstory` 和 `temperature`。backstory 越详细，Agent 行为越可控。

**Q: 任务间如何传递数据？**
A: 使用 `context=[前序任务]` 参数，CrewAI 自动处理传递。

**Q: 如何控制成本？**
A: 使用 `max_rpm` 限流，配合 `utils/cost_tracker.py` 监控。

## 扩展建议

1. **多语言支持**：增加 language 参数，使用对应的 prompt
2. **图片生成**：集成 DALL-E 或 Midjourney，自动生成配图
3. **发布集成**：对接 Ghost/WordPress API 自动发布

## 参考资料

- [CrewAI 官方文档](https://docs.crewai.com/)
- [LangChain 工具开发指南](https://python.langchain.com/docs/modules/tools/)
- 本书第9章《电商客服案例》（LangGraph 对比）
