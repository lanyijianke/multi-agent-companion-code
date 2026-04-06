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

from typing import Annotated, Sequence, Literal
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph, add_messages
from langgraph.prebuilt import ToolNode


# ===== 步骤1:定义State =====
class AgentState(TypedDict):
    """Agent的状态定义

    messages: 对话历史,使用add_messages reducer自动累积消息
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]


# ===== 步骤2:配置工具和模型 =====
# 定义可用工具:Tavily搜索(需要TAVILY_API_KEY环境变量)
tools = [TavilySearchResults(max_results=1)]

# 配置大模型并绑定工具
# NOTE(Production): 在生产环境中应从环境变量或配置文件读取API密钥
model = ChatOpenAI(model="gpt-4", temperature=0)
model = model.bind_tools(tools)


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

    if last_message.tool_calls:
        return "continue"  # 需要调用工具,继续循环
    else:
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
    }
)

# 添加普通边:工具执行后返回agent
workflow.add_edge("action", "agent")

# 编译图
# NOTE(Production): 添加recursion_limit防止无限循环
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
            if hasattr(last_message, 'content'):
                print(f"内容: {last_message.content}")
            if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
                print(f"工具调用: {last_message.tool_calls}")
            print()

    print("=" * 80)
    print("执行完成!")
