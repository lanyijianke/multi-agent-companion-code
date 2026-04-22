"""
==================================================================================
[Agent工具循环] - LangGraph条件边与循环示例
==================================================================================
本示例展示Agent如何循环调用工具。

核心概念:
1. Conditional Edge - 根据状态决定流转路径
2. 循环边 - 从工具节点返回Agent节点,形成循环
3. ToolNode - 预构建的工具执行组件
4. Reducer - add_messages自动累积消息历史

代码来源:改编自LangGraph官方graphs/agent.py示例
==================================================================================
"""

import json
import os
from pathlib import Path
from typing import Annotated, Sequence, Literal

from typing_extensions import TypedDict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, add_messages
from langgraph.prebuilt import ToolNode


# ==================================================================================
# [模型客户端构建]
# ==================================================================================
def build_chat_model():
    """从 model_configs.json 或环境变量构建 ChatOpenAI 客户端。

    优先级：
    1. 项目根目录 model_configs.json 中 MODEL_PROVIDER 指定的 provider（默认 volc_engine）
    2. 环境变量 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
    """
    config_path = None
    for parent in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        candidate = parent / "model_configs.json"
        if candidate.exists():
            config_path = candidate
            break

    provider = os.getenv("MODEL_PROVIDER", "volc_engine")

    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8")).get(provider, {})
        if cfg.get("api_key"):
            return ChatOpenAI(
                model=cfg["model"],
                base_url=cfg.get("base_url"),
                api_key=cfg["api_key"],
                temperature=0,
            )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "未找到模型配置。请在项目根目录配置 model_configs.json，"
            "或设置环境变量 OPENAI_API_KEY（及可选的 OPENAI_BASE_URL、OPENAI_MODEL）。"
        )
    model_name = os.getenv("OPENAI_MODEL", "gpt-4")
    kwargs = {"model": model_name, "api_key": api_key, "temperature": 0}
    if os.getenv("OPENAI_BASE_URL"):
        kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
    return ChatOpenAI(**kwargs)


# ==================================================================================
# [工具构建]
# ==================================================================================
def build_tools():
    """构建示例工具列表。

    如果配置了 TAVILY_API_KEY，使用真实的 Tavily 搜索；否则使用一个本地模拟工具，
    保证读者在没有 Tavily 账号的情况下也能观察 Agent-Tool 循环的机制。
    """
    if os.getenv("TAVILY_API_KEY"):
        from langchain_community.tools.tavily_search import TavilySearchResults
        return [TavilySearchResults(max_results=1)]

    @tool
    def mock_search(query: str) -> str:
        """搜索网络信息并返回简短结果。输入为查询关键词。"""
        # 本地模拟数据，便于在没有外部搜索 API 的环境下运行示例
        canned = {
            "weather": "San Francisco 目前多云，气温 18 摄氏度，湿度 72%。",
            "天气": "旧金山目前多云，气温 18 摄氏度，湿度 72%。",
        }
        lower = query.lower()
        for key, answer in canned.items():
            if key in lower:
                return answer
        return f"（模拟结果）未找到关于 “{query}” 的精确信息，请换一个关键词尝试。"

    return [mock_search]


# ===== 步骤1:定义State =====
class AgentState(TypedDict):
    """Agent的状态定义

    messages: 对话历史,使用add_messages reducer自动累积消息
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ===== 步骤2:配置工具和模型 =====
tools = build_tools()
model = build_chat_model().bind_tools(tools)


# ===== 步骤3:定义节点 =====
def call_model(state: AgentState) -> dict:
    """Agent节点:调用大模型,决定是否使用工具

    大模型会分析消息历史,决定:
    - 如果需要更多信息,返回tool_calls(工具调用请求)
    - 如果信息充足,返回普通消息(最终回复)
    """
    messages = state["messages"]
    response = model.invoke(messages)
    return {"messages": [response]}


# 使用预构建的ToolNode执行工具调用
tool_node = ToolNode(tools)


# ===== 步骤4:定义条件边的路由函数 =====
def should_continue(state: AgentState) -> Literal["continue", "end"]:
    """条件函数:决定下一步流转路径

    检查最后一条消息:
    - 如果包含tool_calls,返回"continue",流转到工具节点
    - 如果没有tool_calls,返回"end",结束流程
    """
    messages = state["messages"]
    last_message = messages[-1]

    if getattr(last_message, "tool_calls", None):
        return "continue"  # 需要调用工具,继续循环
    return "end"  # 不需要工具,结束


# ===== 步骤5:构建图 =====
workflow = StateGraph(AgentState)

# 添加节点
workflow.add_node("agent", call_model)  # Agent节点
workflow.add_node("action", tool_node)  # 工具节点

# 设置入口
workflow.set_entry_point("agent")

# 添加条件边:从agent根据should_continue的返回值决定流转
workflow.add_conditional_edges(
    "agent",  # 源节点
    should_continue,  # 条件函数
    {
        "continue": "action",  # 如果返回"continue",流转到action
        "end": END,  # 如果返回"end",结束流程
    },
)

# 添加普通边:工具执行后返回agent
workflow.add_edge("action", "agent")

# 编译图
# NOTE(Production): 调用时可通过 config={"recursion_limit": N} 限制递归深度
graph = workflow.compile()


# ===== 步骤6:运行示例 =====
if __name__ == "__main__":
    # 用户提问
    inputs = {"messages": [HumanMessage(content="What is the weather in San Francisco?")]}

    print("开始执行Agent工具循环...")
    print("=" * 80)

    # 流式执行,打印每个节点的输出
    for output in graph.stream(inputs):
        for key, value in output.items():
            print(f"\n--- {key} 节点 ---")
            last_message = value["messages"][-1]
            if hasattr(last_message, "content"):
                print(f"内容: {last_message.content}")
            if getattr(last_message, "tool_calls", None):
                print(f"工具调用: {last_message.tool_calls}")
            print()

    print("=" * 80)
    print("执行完成!")
