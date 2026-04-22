# 第11章 投资研究智能体协作系统

本目录包含第11章"投资研究案例"的配套代码，演示如何使用 AutoGen 框架（0.4+ 版本）构建对话驱动的多智能体投资研究系统。

> **配套代码与书稿的关系**：书稿中的代码片段（如 `create_model_client()` 和 `OpenAIChatCompletionClient(...)`）为概念示例，聚焦于 AutoGen 的 AssistantAgent、RoundRobinGroupChat 和多智能体讨论机制。配套代码在此基础上补充了 `config.py` 的统一配置读取、模型客户端在 OpenAI/非 OpenAI 场景下的分支处理（非 OpenAI 模型需要传入 model_info 和 base_url）、带时间戳的输出目录管理等工程化细节，可以直接运行。

## 输出

运行 `main.py` 时，报告默认写入本章目录下的 `output/` 子目录（文件名格式 `YYYYMMDD_HHMMSS_report_SYMBOL.txt`）。可以通过 `REPORT_DIR` 环境变量重定向到其它位置：

```bash
REPORT_DIR=/tmp/investment-reports python main.py AAPL
```

## 项目结构

```
第11章_投资研究案例/
├── config.py              # 配置管理（大模型、AutoGen 运行时配置）
├── main.py                # 主程序入口
├── research_chat.py       # RoundRobinGroupChat 管理核心模块
├── tools/                 # 工具函数
│   ├── __init__.py
│   ├── stock_data.py      # 股票基本数据获取
│   └── technical.py       # 技术指标和风险计算
├── agents/                # 智能体定义
│   ├── __init__.py
│   ├── fundamentals.py    # 基本面分析师 (fundamentals_analyst)
│   ├── technical.py       # 技术分析师 (technical_analyst)
│   ├── risk.py            # 风险评估师 (risk_assessor)
│   └── advisor.py         # 投资顾问 (investment_advisor)
├── requirements.txt       # 依赖列表
└── README.md              # 本文件
```

## 快速开始

### 1. 安装依赖

```bash
cd companion_code/下册/第11章_投资研究案例
pip install -r requirements.txt
```

注意：本案例使用 AutoGen 0.4+ 版本的新 API（`autogen_agentchat`、`autogen_ext`）。

### 2. 配置模型

确保项目根目录下的 `model_configs.json` 已正确配置，或设置环境变量：

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # 可选
export OPENAI_MODEL="gpt-4"  # 可选，默认 gpt-4o-mini
```

### 3. 运行演示

```bash
# 交互式输入股票代码
python main.py

# 或直接指定股票
python main.py AAPL
python main.py MSFT
python main.py GOOGL
```

## 核心概念

### 对话驱动范式

本案例展示了 AutoGen 的对话驱动（Conversation-Driven）范式：

- **智能体通过对话协作**：不是预定义的工作流，而是通过消息交流动态推进
- **RoundRobinGroupChat**：按顺序轮流发言，管理多智能体间的消息共享
- **自然的讨论流程**：智能体可以互相质疑、补充，形成真实的团队讨论

### 投资研究团队

系统包含四个专业智能体（注意：AutoGen 0.4+ 要求 name 只能使用字母、数字、_、-）：

| 智能体名称 | 角色 | 职责 |
|-----------|-----|------|
| fundamentals_analyst | 基本面分析师 | 财务数据和估值分析 |
| technical_analyst | 技术分析师 | 价格趋势和技术指标 |
| risk_assessor | 风险评估师 | 风险识别和评估 |
| investment_advisor | 投资顾问 | 综合决策和建议 |

### 讨论流程

```
用户输入股票代码
    ↓
预先获取基本面/技术面/风险数据
    ↓
RoundRobinGroupChat 讨论（轮流发言）
    ↓
投资顾问综合意见给出建议
    ↓
输出投资建议报告
```

## 代码要点

### RoundRobinGroupChat 创建（AutoGen 0.4+ API）

```python
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination

# 创建终止条件
termination = MaxMessageTermination(max_messages=12)

# 创建轮询群聊
team = RoundRobinGroupChat(
    participants=[analyst1, analyst2, analyst3, advisor],
    termination_condition=termination,
)

# 异步运行讨论
result = await team.run(task="请分析股票 AAPL")
```

### 智能体创建（AutoGen 0.4+ API）

```python
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# 创建模型客户端
model_client = OpenAIChatCompletionClient(
    model="gpt-4",
    api_key=api_key,
)

# 创建智能体（name 必须使用英文）
agent = AssistantAgent(
    name="fundamentals_analyst",  # 不能使用中文
    model_client=model_client,
    system_message="你是一位专业的基本面分析师...",
    description="基本面分析师：专注财务数据和估值分析",
)
```

## 模拟模式

当 `yfinance` 无法获取真实数据时（网络问题或非交易时间），系统会自动切换到模拟数据模式，支持以下演示股票：

- AAPL (苹果)
- MSFT (微软)  
- GOOGL (谷歌)

## 输出示例

```
============================================================
投资研究报告 - AAPL
============================================================

【讨论过程摘要】
----------------------------------------

📢 基本面分析师:
从财务数据来看，苹果公司当前市盈率为28.5，略高于行业平均...

📢 技术分析师:
技术面显示 MACD 金叉，RSI 为58.5处于中性区域...

📢 风险评估师:
年化波动率25.3%属于中等水平，最大回撤-18.5%...

📢 投资顾问:
综合各方观点，给出以下投资建议...

------------------------------------------------------------
【最终投资建议】
----------------------------------------
投资评级：买入
综合评分：7.5/10
核心理由：
1. 估值合理，基本面稳健
2. 技术面趋势向上
风险提示：关注市场整体波动
操作建议：可以分批建仓

============================================================
```

## 扩展方向

1. **增加更多分析维度**：如宏观经济分析师、行业分析师
2. **自定义发言选择**：根据讨论内容动态选择下一个发言者
3. **人在环模式**：在关键决策点引入人类审核
4. **消息压缩**：处理长对话时压缩历史消息

## 注意事项

- 本代码仅供学习演示，不构成任何投资建议
- 实际投资决策请咨询专业人士
- API 调用会产生费用，请注意控制调用次数
