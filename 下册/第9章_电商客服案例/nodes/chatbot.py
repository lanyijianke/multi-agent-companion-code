from langchain_core.messages import SystemMessage, AIMessage
from langgraph.prebuilt.tool_node import ToolNode
from state import AgentState
from tools.rag_tool import lookup_policy
from tools.order_tool import query_order
from tools.refund_tool import process_refund
from utils.model_factory import get_chat_model

# 1. 准备工具集
tools = [lookup_policy, query_order, process_refund]

# 2. 构建带有工具的模型 (ReAct Agent)
llm = get_chat_model(temperature=0)
llm_with_tools = llm.bind_tools(tools)

def chatbot_node(state: AgentState):
    """执行智能体节点：根据历史消息和工具结果生成回复"""
    messages = state["messages"]
    
    # [Advanced Memory] 如果有摘要，把它作为 SystemMessage 插入到 context 最前面
    summary = state.get("summary", "")
    if summary:
        system_msg = SystemMessage(content=f"Previous conversation summary: {summary}")
        # 注意：这里只是临时插入 context 给模型看，不改变实际 messages state
        messages = [system_msg] + messages

    response = llm_with_tools.invoke(messages)
    
    # [Dynamic Tooling] 动态工具确认机制
    # 检查模型是否想调用敏感工具 (如 process_refund)
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == "process_refund":
                # 拦截！不直接返回 tool_call 让 ToolNode 执行
                # 而是构造一个 "申请确认" 的回复
                print(f">>> [System] Intercepted sensitive tool call: {tool_call['name']}")
                
                confirmation_msg = AIMessage(content=f"⚠️ 敏感操作确认：\n我即将为您提交退款申请。\n - 订单: {tool_call['args'].get('order_id')}\n - 原因: {tool_call['args'].get('reason')}\n\n您确认要继续吗？(输入 'yes' 继续，'no' 取消)")
                
                # 保存这个 pending 的调用到 state，供后续 HumanReview 恢复使用
                return {
                    "messages": [confirmation_msg],
                    "pending_tool_call": tool_call
                }

    return {"messages": [response]}

# 3. 导出 ToolNode 供图使用
# tool_node 会自动执行 chatbot 生成的 tool_calls
tool_node = ToolNode(tools)
