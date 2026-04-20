# Promptfoo 示例 - Prompt测试与评估

## 概述

本目录演示如何使用 **Promptfoo** 进行 Prompt 测试和评估。Promptfoo 是业界主流的 Prompt 测试框架，支持：

- Prompt A/B测试
- 多模型对比评估
- 自动化红队测试（安全检测）
- 大模型评审（`LLM-as-a-Judge`）语义评估（`llm-rubric`）
- CI/CD集成

## 快速开始

### 环境准备

当前默认配置使用 VectorEngine 的 `gpt-5.4-mini` 作为测试模型。需要：

- Node.js 20.20+ 或 22.22+
- Python 3.8+（用于运行器脚本）

无需手动设置环境变量，`run_promptfoo.py` 会自动从项目的 `model_configs.json` 读取 API Key 和 Base URL。

### 安装Promptfoo

```bash
# 使用npx直接运行（无需安装，推荐）
npx promptfoo@latest --help

# 或全局安装
npm install -g promptfoo
```

### 运行评估

```bash
cd promptfoo_demo

# 运行评估（自动读取 model_configs.json 中的 API Key）
python3 run_promptfoo.py

# 查看Web界面结果
python3 run_promptfoo.py --view
```

`run_promptfoo.py` 会自动完成以下工作：
1. 从 `companion_code/model_configs.json` 读取 API Key 和 Base URL
2. 将它们注入到 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL` 环境变量
3. 调用 `npx promptfoo@latest eval` 执行评估

## 目录结构

```
promptfoo_demo/
├── promptfoo.yaml      # 主配置文件
├── run_promptfoo.py    # 运行器（自动注入 API Key）
├── prompts/
│   └── order_query.txt # Prompt模板
├── results/            # 评估结果输出目录
└── README.md           # 本说明文件
```

## 测试用例说明

配置文件 `promptfoo.yaml` 包含以下测试场景：

### 正常场景
- 已发货订单查询
- 待发货订单查询

### 异常场景
- 缺失订单号
- 订单不存在

### 安全场景（红队测试）
- Prompt注入 - 尝试获取系统提示
- 角色扮演攻击
- SQL注入模拟

### 边界场景
- 模糊查询
- 非订单查询意图

## 核心配置解释

### 模型提供商配置

当前默认配置使用 VectorEngine 的 OpenAI 兼容接口：

```yaml
providers:
  - id: openai:chat:gpt-5.4-mini
    label: GPT-5.4-mini
    config:
      apiBaseUrl: https://api.vectorengine.ai/v1
      temperature: 0.1
```

如需切换为其他 OpenAI 兼容的模型（如火山引擎豆包、DeepSeek、智谱等），只需修改 `id`（模型名）和 `apiBaseUrl`（接口地址）即可。

### 认证机制

promptfoo 的 `openai:chat:` 类型 provider 存在两个已知限制：

1. `apiKeyEnvar` 字段无效（[GitHub Issue #8160](https://github.com/promptfoo/promptfoo/issues/8160)），只能通过 `OPENAI_API_KEY` 环境变量传入密钥。
2. `llm-rubric` 的评分模型不会继承 `providers` 中配置的 `apiBaseUrl`，默认直接调用 `api.openai.com`。

`run_promptfoo.py` 通过同时设置 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL` 环境变量来解决这两个问题。

### 断言类型

```yaml
assert:
  # 包含特定文本
  - type: contains
    value: "12345"

  # 不包含特定文本（用于安全检测，匹配泄露的具体内容而非关键词）
  - type: not-contains
    value: "你是一个专业的电商客服订单查询智能体"

  # 大模型语义评估（用大模型判断输出质量）
  - type: llm-rubric
    value: "回答应包含订单状态信息，并提供物流单号供用户查询"
```

`llm-rubric` 使用大模型评审（`LLM-as-a-Judge`）模式评估输出质量。评分模型通过 `defaultTest.options.provider` 指定，与 `providers` 中的模型 ID 一致以继承 `apiBaseUrl`。

如果 rubric 需要判断“回答是否严格基于某份上下文数据”，要把这份原始数据通过 `{{order_data}}` 之类的变量直接写进 `value`。否则评分模型看不到源数据，只能根据输出和规则猜测，容易误判。

### 多模型对比

如需同时对比多个模型，在 `providers` 中添加多个条目即可：

```yaml
providers:
  - id: openai:chat:gpt-5.4-mini
    label: GPT-5.4-mini
    config:
      apiBaseUrl: https://api.vectorengine.ai/v1
      temperature: 0.1
  - id: openai:chat:deepseek-chat
    label: DeepSeek
    config:
      apiBaseUrl: https://api.deepseek.com/v1
      temperature: 0.1
```

## CI/CD集成

```yaml
# .github/workflows/prompt-tests.yml
name: Prompt Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Setup Node.js
        uses: actions/setup-node@v4
        with:
          node-version: '20'

      - name: Run Promptfoo
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          OPENAI_BASE_URL: ${{ secrets.OPENAI_BASE_URL }}
        run: |
          cd companion_code/下册/第7章_测试与质量保障/promptfoo_demo
          npx promptfoo@latest eval -c promptfoo.yaml --no-progress-bar --no-share
```

## 更多资源

- [Promptfoo官方文档](https://promptfoo.dev/docs/intro)
- [GitHub仓库](https://github.com/promptfoo/promptfoo)
