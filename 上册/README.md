# 上册配套代码 - 多智能体系统基础与框架实践

本目录包含《多智能体开发实战》上册（第3-10章）的配套代码，涵盖智能体核心技术与三大主流框架的深度实践。

## ⚡ 快速开始

### 1. 配置API密钥
```bash
# 复制环境变量模板
cp .env.example .env

# 编辑.env填入你的API密钥
# 支持：OpenAI、火山引擎、智谱、月之暗面等兼容OpenAI的服务
```

### 2. 环境准备

**方案A - 使用已有虚拟环境（推荐）：**
```bash
# 大部分示例（Python 3.10+）
source ../venv/bin/activate

# CrewAI专用（Python 3.12）
source ../venv_crewai/bin/activate
```

**方案B - 新建虚拟环境：**
```bash
# 通用环境（第3-9章）
python3 -m venv venv
source venv/bin/activate
pip install -r requirements_frameworks.txt

# CrewAI环境（第10章，需Python 3.12）
python3.12 -m venv venv_crewai
source venv_crewai/bin/activate
pip install crewai langchain-openai
```

### 3. 运行示例
```bash
# 一键加载环境变量
source setup_env.sh

# 运行任意章节示例
python 第3章_智能体上下文工程/conflict_resolution_demo.py
python 第8章_AutoGen框架技术深度解析/01_writer_critic_demo.py
```

## 📚 章节总览

### 第3章 智能体上下文工程
| 文件 | 说明 | 需要API |
|------|------|---------|
| conflict_resolution_demo.py | 多智能体冲突检测与分级解决策略 | ✅ |
| retrieval_augmented_generation_demo.py | RAG检索增强生成管道 | ✅ |
| context_building_demo.py | 分层上下文组装 | ✅ |
| context_compression_demo.py | 上下文压缩（渐进式/提取式/抽象式/自适应） | ✅ |

---

### 第4章 智能体工具生态与集成技术
| 文件 | 说明 | 需要API |
|------|------|---------|
| tool_calling_security_framework_demo.py | 权限管理、参数验证、执行监控 | ✅ |
| tool_discovery_selection_demo.py | 工具发现与智能选择 | ✅ |

---

### 第5章 智能体通信标准协议（A2A与MCP）
| 文件 | 说明 | 需要API |
|------|------|---------|
| a2a_official_demo.py | A2A协议官方SDK演示 | ✅ |
| a2a_agent_card.json | 智能体身份卡片配置 | ❌ |
| mcp_fastmcp_demo.py | MCP协议FastMCP服务器演示 | ❌ |
| hybrid_official_demo.py | A2A+MCP混合协议演示 | ✅ |

---

### 第6章 智能体交流与用户体验设计
| 文件 | 说明 | 需要API |
|------|------|---------|
| intent_clarification.py | 置信度驱动的意图识别与澄清 | 可选 |
| personality_config.py | 人格配置与响应风格化 | 可选 |
| context_memory.py | 分层上下文记忆（短期/中期/长期） | ❌ |

---

### 第7章 智能体可解释性与透明度设计
| 文件 | 说明 | 需要API |
|------|------|---------|
| decision_chain_tracking_demo.py | 决策链追踪与可视化 | ❌ |
| confidence_uncertainty_demo.py | 置信度评估与不确定性管理 | 可选 |

---

### 第8章 AutoGen框架技术深度解析
| 文件 | 说明 | 需要API |
|------|------|---------|
| 01_writer_critic_demo.py | Writer-Critic双智能体协作 | ✅ |
| 02_countdown_demo.py | 倒数计数底层机制(Core API) | ❌ |
| 03_travel_planning_demo.py | 旅行规划群聊(4智能体) | ✅ |

---

### 第9章 LangGraph框架技术深度解析
| 文件 | 说明 | 需要API |
|------|------|---------|
| 01_simple_graph_demo.py | 简单图结构(25行代码) | ❌ |
| 02_agent工具循环.py | Agent工具循环 | ✅ + TAVILY |
| 03_并行子图.py | 并行处理与子图复用 | ❌ |

---

### 第10章 CrewAI框架技术深度解析
| 文件 | 说明 | 需要API |
|------|------|---------|
| 01_xiaohongshu_content_demo.py | 小红书内容创作(纯Python) | ✅ |
| 02_job_posting_demo/ | 配置驱动项目(YAML+装饰器) | ✅ |

## ⚠️ 注意事项

### 框架版本冲突
CrewAI与其他框架有依赖冲突，需使用独立虚拟环境：
- 通用环境 - 第3-9章（Python 3.10+）
- CrewAI环境 - 第10章（Python 3.12）

### 第三方API支持
代码已适配非OpenAI模型，配置BASE_URL即可使用火山引擎等服务：
```bash
OPENAI_BASE_URL=https://ark.cn-beijing.volces.com/api/v3
OPENAI_MODEL=doubao-seed-1-8-251228
```

### 智能体名称限制
AutoGen不支持中文智能体名称，第8章代码已使用英文名（如`writer`而非`作家`）。

### 通用工具库
第3-7章的示例依赖上级目录的`model_tools`工具库，路径自动处理无需额外配置。

## 🔧 常见问题

### Q: 运行出错"OPENAI_API_KEY未设置"
A: 检查是否正确配置.env文件，或运行`source setup_env.sh`加载环境变量。

### Q: 模块导入失败
A: 确保从上册目录运行代码，或检查`PYTHONPATH`是否包含上级目录。

### Q: CrewAI安装失败
A: CrewAI需要Python 3.12，使用`python3.12 -m venv venv_crewai`创建环境。

### Q: 火山引擎API报错"model_info required"
A: 代码已自动处理，确保设置正确的OPENAI_MODEL环境变量。

### Q: MCP示例如何运行
A: 需安装MCP SDK: `pip install "mcp[cli]"`，然后使用`mcp run mcp_fastmcp_demo.py`。

## 📁 目录结构

```
上册/
├── .env.example              # 环境变量模板
├── setup_env.sh              # 快速启动脚本
├── requirements_frameworks.txt # 依赖包清单
├── 第3章_智能体上下文工程/
├── 第4章_智能体工具生态与集成技术/
├── 第5章_智能体通信标准协议A2A与MCP/
├── 第6章_智能体交流与用户体验设计/
├── 第7章_智能体可解释性与透明度设计/
├── 第8章_AutoGen框架技术深度解析/
├── 第9章_LangGraph框架技术深度解析/
└── 第10章_CrewAI框架技术深度解析/
```

## 📚 相关资源

- [model_tools工具库](../model_tools/) - 统一的大模型调用封装
- [上级目录requirements.txt](../requirements.txt) - 完整依赖清单
- [火山引擎方舟文档](https://www.volcengine.com/docs/82379)