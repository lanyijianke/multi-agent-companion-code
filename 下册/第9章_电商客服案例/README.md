# 第9章 电商客服智能体系统 - 配套代码

本目录包含《多智能体开发实战》第9章案例的完整参考实现。该系统基于 **LangGraph 1.0+** 构建，展示了状态管理、条件路由、持久化和人在环 (Human-in-the-loop) 等核心能力。

> **配套代码与书稿的关系**：书稿中的代码片段为概念示例，聚焦于 LangGraph 的图编排与状态设计。本目录下的配套代码是可直接运行的完整实现，包含 `config.py` 从根目录 `model_configs.json` 读取配置、多节点编排、FastAPI 入口、检查点持久化等工程化细节。

## 目录结构

```
.
├── database/               # 数据库层 (SQLAlchemy)
│   ├── schema.py           # 订单/工单表模型
│   ├── mock_data.py        # 初始化模拟数据
│   └── personality_config.json  # 智能体人设配置
├── tools/                  # 工具层
│   ├── order_tool.py       # SQL 订单查询
│   ├── product_tool.py     # 商品/库存查询
│   ├── refund_tool.py      # 退款处理 (模拟)
│   ├── rag_tool.py         # 知识库检索 (FAISS)
│   └── marketing_tool.py   # 优惠券发放
├── nodes/                  # 节点层
│   ├── coordinator.py      # 协调者 (意图识别+情感路由)
│   ├── presales.py         # 售前导购智能体
│   ├── aftersales.py       # 售后服务智能体
│   ├── complaint.py        # 投诉处理智能体
│   ├── guardrails.py       # 输入/输出安全护栏
│   ├── intent_clarifier.py # 意图澄清节点
│   ├── human_review.py     # 人工审核节点
│   ├── summarizer.py       # 对话摘要节点
│   ├── critic.py           # 质量审计节点
│   └── chatbot.py          # 通用执行智能体 (ReAct)
├── utils/                  # 工具模块
│   ├── model_factory.py    # 大模型工厂 + 重试机制
│   ├── personality.py      # 人设管理器
│   ├── agent_factory.py    # 智能体工厂
│   ├── user_system.py      # 用户画像系统
│   ├── metrics_collector.py # 指标收集器
│   └── cost_tracker.py     # 成本追踪器
├── test/                   # 测试
│   ├── test_routing.py     # 路由逻辑单元测试
│   └── test_agents.py      # 智能体权限测试
├── state.py                # 状态定义 (AgentState)
├── graph.py                # 图编排 (StateGraph)
├── config.py               # 配置管理
└── api.py                  # Web API 入口 (FastAPI/Uvicorn)
```

## 环境安装

1. **激活统一虚拟环境**:
   本项目使用统一的虚拟环境，位于 `companion_code/venv`。

```bash
source ../../../venv/bin/activate
```

2. **安装本章依赖**:

```bash
pip install -r requirements.txt
```

3. **配置 API Key**:
   本项目已配置为自动读取根目录的 `model_configs.json`，无需手动设置环境变量。
   确保 `model_configs.json` 中包含有效的 `volc_engine` 和 `siliconflow` 配置。

## 运行演示

本项目仅提供 Web API 模式，支持 REST API 访问和简易前端界面。

### 启动服务

两种方式任选其一：

```bash
# 方式 1：直接运行 api.py（推荐，不用学 uvicorn 命令）
python api.py

# 方式 2：通过 uvicorn 启动（便于自定义 worker 数量等）
uvicorn api:app --host 0.0.0.0 --port 8000
```

如果 8000 端口被占用，可以通过环境变量指定其它端口：

```bash
API_PORT=8765 python api.py
```

### 访问界面

启动成功后访问（`PORT` 按实际端口替换）：
- **Web 聊天界面**: `http://localhost:PORT/ui/`
- **API 文档 (Swagger)**: `http://localhost:PORT/docs`

### 可配置的环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| `API_PORT` | 8000 | API 服务监听端口 |
| `API_HOST` | 0.0.0.0 | API 服务监听地址 |
| `CHECKPOINT_DB_PATH` | `database/checkpoints.db` | LangGraph 检查点数据库路径 |
| `API_BASE_URL` | `http://localhost:8000` | 压测脚本 `test_concurrency_simple.py` 连接的服务地址 |

### API 调用示例

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "你好，我想了解退货政策", "session_id": "test-001"}'
```

### SQLite 状态持久化

会话状态自动持久化到 `database/checkpoints.db`，重启服务后会话可恢复。

### 演示场景指南

**场景 1: 正常咨询 (RAG & SQL)**
> User: 你们的退货政策是怎样的？
> AI: (调用 lookup_policy) 7天内无理由...

> User: 帮我查下订单 ORDER_002
> AI: (调用 query_order) AirPods Pro, 状态 pending...

**场景 2: 情感风控 (Interrupt)**
> User: 气死我了，垃圾服务，我要退款！
> (Coordinator 识别 sentiment='negative')
> System: User sentiment is NEGATIVE. Routing to Human Review.
> System: Current State suspended at: ['human_review']

此时程序会暂停，等待人工输入：
> [Human Admin] 输入 'approve' 放行...

---

## 🆕 新增特性（教学补充）

本章代码在保持教学友好性的前提下，补充了以下工程实践元素，帮助读者建立生产意识：

### 📊 基础监控与指标追踪

**功能说明**：
- 自动追踪意图识别、情感分析的分布统计
- 记录关键操作的响应时间（协调者分析、工具调用等）
- 会话结束时输出完整统计报告

**使用方式**：
```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# 对话结束后（输入 q 退出）会自动输出:
# ===============================================
# 📊 会话统计报告
# ===============================================
# 会话时长: 125.3秒
#
# 📋 意图分布:
#   - consult: 3次
#   - refund: 1次
#
# 😊 情感分布:
#   😐 neutral: 3次
#   😞 negative: 1次
#
# ⏱️  性能统计:
#   - coordinator_analysis:
#     平均: 845ms | 最大: 1203ms | 次数: 4
# ===============================================
```

**教学价值**：
- 了解系统运行的整体情况
- 培养监控意识（哪些指标值得关注）
- 为后续学习可观测性打下基础

---

### 💰 成本追踪与优化

**功能说明**：
- 基于 `tiktoken` 估算 Token 消耗
- 实时显示每次大模型调用的成本
- 提供成本优化建议

**示例输出**：
```bash
[Coordinator] Result: intent='refund' sentiment='negative' (耗时: 423ms, 成本: ¥0.0012)

# 会话结束时:
💰 总成本: ¥0.0567
按模型分类:
  - doubao-pro-4k: ¥0.0543
  - bge-m3: ¥0.0024

调用次数:
  - 大模型调用: 15次
  - Embedding 调用: 6次
  - 平均每次: ¥0.0038

💡 优化建议:
✅ Token 使用合理，暂无优化建议
```

**成本优化提示**（代码注释中）：
```python
# 【成本优化提示】
# 向量检索相对便宜 (~¥0.0002/1K tokens)
# 但如果查询频繁，可以考虑：
# 1. 缓存常见问题的答案
# 2. 使用更便宜的检索策略（如关键词匹配）
```

**教学价值**：
- 建立成本意识（不同操作的成本差异）
- 了解 Token 计数的基本原理
- 思考成本与质量的平衡

---

### 🛡️ 错误处理与降级策略

**功能说明**：
- 大模型调用自动重试（带指数退避）
- 向量库初始化失败时降级到关键词匹配
- 多级降级确保系统基本可用

**重试机制**（`utils/model_factory.py`）：
```python
@with_retry(max_attempts=3, delay_seconds=1, backoff_factor=2)
def call_llm_safely(llm, input_data):
    """
    带重试的安全大模型调用
    - 首次失败：等待 1秒重试
    - 二次失败：等待 2秒重试
    - 三次失败：抛出异常
    """
    return llm.invoke(input_data)
```

**降级策略**（`tools/rag_tool.py`）：
```
【多级降级】
1. 优先使用向量检索（语义理解，准确度高）
   ↓ 失败
2. 降级到关键词匹配（基本可用）
   ↓ 失败
3. 引导用户联系人工客服
```

**测试降级**：
```bash
# 删除向量库索引，触发降级
rm -rf faiss_index/

uvicorn api:app --host 0.0.0.0 --port 8000
# 输出:
# ⚠️  Warning: 向量库初始化失败: ...
# 📋 【降级策略】将使用关键词匹配作为备选方案（基本功能仍可用）

# 仍然可以正常查询（使用关键词匹配）
> User: 退货政策是什么？
> AI: [备选方案-关键词匹配] 退货政策：商品签收7天内可无理由退货...
```

**教学价值**：
- 理解系统韧性的重要性
- 学习优雅降级的思路
- 应对生产环境的不确定性

---

### ⚙️ 配置管理优化

**启动时配置验证**（`config.py`）：
```python
# 程序启动时自动验证配置
✅ 配置验证通过

# 如果配置有问题，会提前报错：
❌ 错误: 找不到 model_configs.json
   预期路径: /path/to/model_configs.json
   请确保配置文件存在
```

**环境变量支持**：
```bash
# 详细调试模式（开发环境）
LOG_LEVEL=DEBUG uvicorn api:app --host 0.0.0.0 --port 8000

# 生产模式（JSON 日志）
LOG_LEVEL=INFO uvicorn api:app --host 0.0.0.0 --port 8000
```

**教学价值**：
- 展示配置管理的最佳实践
- 提前发现配置问题（避免运行到一半才报错）
- 了解环境变量的使用场景

---

## 🚀 从 Demo 到生产的演进路径

本章代码适合**学习和原型验证**。如果要用于生产环境，建议按以下路径演进：

### 第一阶段：MVP（最小可行产品） - 1-2周

**目标**：让系统能对外提供服务

- [ ] **持久化升级**：替换 `MemorySaver` 为 Redis/PostgreSQL
- [ ] **API 接口**：使用 FastAPI 提供 REST API
- [ ] **Web 界面**：简单的聊天界面（可用 Streamlit 快速搭建）
- [ ] **部署**：单机部署或小型云服务器（如阿里云ECS）

**参考方案**：
```python
# FastAPI 接口示例
from fastapi import FastAPI
app = FastAPI()

@app.post("/chat")
async def chat(message: str, session_id: str):
    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke({"messages": [HumanMessage(content=message)]}, config)
    return {"response": result["messages"][-1].content}
```

---

### 第二阶段：生产就绪 - 1-2个月

**目标**：满足企业级可用性要求

- [ ] **可观测性**：集成 Prometheus + Grafana 监控（替代内存指标）
- [ ] **合规安全**：
  - GDPR 基础合规（用户同意、数据删除）
  - PII 脱敏（使用 Presidio 自动脱敏）
  - API 认证（JWT Token）
- [ ] **高可用**：
  - 负载均衡（Nginx）
  - 水平扩展（多实例部署）
  - 健康检查和自动重启
- [ ] **CI/CD**：
  - 自动化测试（单元测试、集成测试）
  - 自动部署流程

**关键指标**：
- SLA: 99% 可用性
- P95 响应时间 < 3秒
- 每日成本 < ¥100

---

### 第三阶段：规模化 - 3-6个月

**目标**：支持大规模用户和复杂场景

- [ ] **容器化编排**：Kubernetes 部署
- [ ] **多渠道接入**：Web、微信、App、电话等
- [ ] **高级 AI 能力**：
  - 个性化（用户画像、推荐）
  - 主动服务（预测问题、主动触达）
  - 多模态（图片、语音）
- [ ] **A/B 测试**：不同提示词版本对比实验
- [ ] **多区域部署**：跨地域高可用

**关键指标**：
- SLA: 99.9% 可用性
- 支持 1000+ 并发用户
- AI 解决率 > 80%

---

## 常见问题 (FAQ)

### Q: 为什么监控指标只记录在内存中？
**A**: 为了教学简化。生产环境应该使用时序数据库（如 Prometheus、InfluxDB）持久化存储指标，并配合 Grafana 可视化。

### Q: 成本追踪准确吗？
**A**: 基于 `tiktoken` 估算，与实际计费可能有 5-10% 偏差（因为不同模型的 tokenizer 略有差异）。精确计费需要调用厂商 API 获取实际消耗。

### Q: 重试3次后仍失败怎么办？
**A**: 当前会抛出异常并终止会话。生产环境应该：
1. 记录详细错误日志
2. 创建工单通知运维
3. 向用户展示友好的错误页面
4. 提供人工客服兜底

### Q: 向量库降级到关键词匹配，准确率会下降吗？
**A**: 会有一定下降。向量检索能理解语义（"退货" ≈ "想退"），而关键词匹配是精确匹配。但关键词匹配作为备选方案，能保证基本可用（总比完全不可用好）。

### Q: 如何自定义日志格式？
**A**: 修改 `api.py` 中的 `structlog.configure()`，参考 [structlog 文档](https://www.structlog.org/)。例如：
```python
structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
        structlog.dev.ConsoleRenderer(colors=True)  # 彩色输出
    ]
)
```

### Q: 如何导出指标数据？
**A**: 指标收集器提供了 `get_raw_data()` 方法：
```python
from utils.metrics_collector import get_global_metrics
import json

metrics = get_global_metrics()
data = metrics.get_raw_data()

# 导出为 JSON
with open("metrics.json", "w") as f:
    json.dump(data, f, indent=2)
```

---

## 参考资源

### 官方文档
- [LangGraph 文档](https://python.langchain.com/docs/langgraph)
- [LangChain 工具使用](https://python.langchain.com/docs/modules/tools/)
- [StructLog 配置](https://www.structlog.org/)

### 生产化最佳实践
- [OpenAI - Building Effective Agents](https://openai.com/index/building-effective-agents/)
- [LangChain Production Best Practices](https://python.langchain.com/docs/guides/productionization/)
- [Google Cloud - AI/ML Best Practices](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)

### 安全合规
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- [GDPR Compliance Guide](https://gdpr.eu/)

---

## 注意事项
- 本代码使用 `MemorySaver` 进行内存持久化，重启程序后记忆会丢失。
- 知识库和数据库均为本地 SQLite/FAISS 模拟，无需安装外部服务。
- 成本估算仅供参考，实际费用以厂商账单为准。
- 降级策略是为了教学演示，生产环境需要更完善的容错机制。
