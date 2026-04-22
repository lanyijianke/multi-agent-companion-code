from typing import Literal
import os
import sqlite3
from langgraph.graph import StateGraph, START, END
import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from state import AgentState

# Agent Nodes
from nodes.coordinator import coordinator_node
from nodes.presales import presales_node, presales_tool_node
from nodes.aftersales import aftersales_node, aftersales_tool_node
from nodes.complaint import complaint_node, complaint_tool_node
from nodes.human_review import human_review_node

# Guardrails & Specs
from nodes.guardrails import input_guard, output_guard
from nodes.summarizer import summarize_conversation
from nodes.critic import critic_node
from nodes.intent_clarifier import intent_clarifier_node  # 【新增】意图澄清

def route_after_input_guard(state: AgentState) -> Literal["coordinator", "end"]:
    if state["messages"][-1].type == "ai":
        return "end"
    return "coordinator"

def route_after_coordinator(state: AgentState) -> Literal["presales", "aftersales", "complaint", "human_review", "intent_clarify", "end"]:
    """路由器：基于语义路由决策分派 (Semantic Routing)"""
    context = state.get("dialog_context")
    if not context:
        return "end"

    # 1. 优先使用 Coordinator (Supervisor) 的明确决策
    next_node = context.get("next_node")
    if next_node:
        print(f">>> [Routing] Semantic Router Decision: {next_node}")
        return next_node
        
    # 2. Fallback (兼容旧逻辑或异常情况)
    intent = context.get("intent")
    sentiment = context.get("sentiment")
    print(f">>> [Routing] Fallback to Rule-based: Intent={intent}")
    
    # 负面情绪优先路由到投诉处理
    if sentiment == "negative": return "complaint"

    if intent == "consult": return "presales"
    if intent in ["refund", "order", "query_order"]: return "aftersales"
    if intent == "complaint": return "complaint"
    if context.get("needs_clarification"): return "intent_clarify"
    
    return "presales"

# === 售前路由 ===
def route_after_presales(state: AgentState) -> Literal["presales_tools", "output_guard"]:
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "presales_tools"
    return "output_guard"

# === 售后路由 (含动态确认) ===
def route_after_aftersales(state: AgentState) -> Literal["aftersales_tools", "human_review", "output_guard"]:
    last_msg = state["messages"][-1]
    
    # 优先检查 Pending Call
    if state.get("pending_tool_call"):
        return "human_review"
        
    if last_msg.tool_calls:
        return "aftersales_tools"
    return "output_guard"

# === 投诉路由 ===
def route_after_complaint(state: AgentState) -> Literal["complaint_tools", "human_review", "output_guard"]:
    last_msg = state["messages"][-1]
    
    # 投诉专员如果觉得搞不定，也可以申请转人工
    # 这里简单判断: 如果没有 tool call 且还在 user loop，就输出
    if last_msg.tool_calls:
        return "complaint_tools"
    return "output_guard"

# === 人工审核后路由 ===
def route_after_human_review(state: AgentState) -> Literal["aftersales_tools", "aftersales", "end"]:
    # 假设目前只有 aftersales 会触发 explicit human tool confirmation
    # 如果确认了工具，去 aftersales 的工具节点
    # 或者通用的工具节点？这里为了逻辑闭环，我们假设敏感操作都在 aftersales
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "aftersales_tools"
    
    # 否则交回给 aftersales 继续对话
    return "aftersales"

# 构建图
workflow = StateGraph(AgentState)

# 1. 注册节点
workflow.add_node("input_guard", input_guard)
workflow.add_node("coordinator", coordinator_node)

workflow.add_node("presales", presales_node)
workflow.add_node("presales_tools", presales_tool_node)

workflow.add_node("aftersales", aftersales_node)
workflow.add_node("aftersales_tools", aftersales_tool_node)

workflow.add_node("complaint", complaint_node)
workflow.add_node("complaint_tools", complaint_tool_node)

workflow.add_node("human_review", human_review_node)
workflow.add_node("intent_clarify", intent_clarifier_node)  # 【新增】
workflow.add_node("output_guard", output_guard)
workflow.add_node("summarizer", summarize_conversation)
workflow.add_node("critic", critic_node)

# 2. 连线 (Workflow Definition)

# Start -> Guard
workflow.add_edge(START, "input_guard")
workflow.add_conditional_edges("input_guard", route_after_input_guard, {"coordinator": "coordinator", "end": END})

# Coordinator -> Specialists
workflow.add_conditional_edges("coordinator", route_after_coordinator, {
    "presales": "presales",
    "aftersales": "aftersales",
    "complaint": "complaint",
    "human_review": "human_review",
    "intent_clarify": "intent_clarify", # 【新增】
    "end": END
})

# 澄清后结束，由用户下一条回复触发新一轮分析
workflow.add_edge("intent_clarify", END)

# PreSales Loop
workflow.add_conditional_edges("presales", route_after_presales, {"presales_tools": "presales_tools", "output_guard": "output_guard"})
workflow.add_edge("presales_tools", "presales")

# AfterSales Loop
workflow.add_conditional_edges("aftersales", route_after_aftersales, {
    "aftersales_tools": "aftersales_tools", 
    "human_review": "human_review",
    "output_guard": "output_guard"
})
workflow.add_edge("aftersales_tools", "aftersales")

# Complaint Loop
workflow.add_conditional_edges("complaint", route_after_complaint, {"complaint_tools": "complaint_tools", "output_guard": "output_guard"})
workflow.add_edge("complaint_tools", "complaint")

# Human Review -> Back to AfterSales context (Simplified)
workflow.add_conditional_edges("human_review", route_after_human_review, {
    "aftersales_tools": "aftersales_tools",
    "aftersales": "aftersales",
    "end": END
})

# Output Guard -> End (Fast Response)
# 【优化】将 Summarizer 和 Critic 移出主链路，避免阻塞用户响应
# 原流程: output_guard -> summarizer -> critic -> END
# 新流程: output_guard -> END
workflow.add_edge("output_guard", END)

# (可选) 如果需要后台运行，可以使用异步任务或单独的 Graph Runner
# workflow.add_edge("output_guard", "summarizer")
# workflow.add_edge("summarizer", "critic")
# workflow.add_edge("critic", END)

# 3. Compile with SQLite Persistence
# 【生产特性】使用 SQLite 持久化会话状态，重启后会话可恢复
# 检查点数据库路径，可通过环境变量 CHECKPOINT_DB_PATH 覆盖，默认放在本章 database/ 目录下
DB_PATH = os.getenv(
    "CHECKPOINT_DB_PATH",
    os.path.join(os.path.dirname(__file__), "database", "checkpoints.db"),
)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

def compile_graph(checkpointer):
    """
    工厂函数：使用指定的 checkpointer 编译图。
    这允许 api.py 在异步上下文中传入 AsyncSqliteSaver。
    """
    return workflow.compile(
        checkpointer=checkpointer, 
        interrupt_before=["human_review"]
    )

# 【默认编译】为了向后兼容 CLI 和简单测试，使用 MemorySaver 作为默认
# 在生产环境 (api.py) 中，应使用 AsyncSqliteSaver 重新编译
from langgraph.checkpoint.memory import MemorySaver
graph = compile_graph(MemorySaver())

# 【正文9.2.4】防止无限循环的配置
# recursion_limit 应在 invoke() 时通过 config 传入：
# graph.invoke(inputs, config={"recursion_limit": 10})
RECURSION_LIMIT = 10
