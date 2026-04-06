from langchain_core.messages import SystemMessage, AIMessage
from langgraph.prebuilt import ToolNode
from state import AgentState
from utils.model_factory import get_chat_model
from tools.rag_tool import lookup_policy
from tools.order_tool import query_order, query_user_orders
from tools.refund_tool import process_refund
from utils.personality import get_agent_persona

# 1. 定义工具集: 售后权限最大 (查订单、退款、查政策)
tools = [query_order, query_user_orders, process_refund, lookup_policy]

# 2. 构建模型
llm = get_chat_model(temperature=0) # 售后必须严谨
llm_with_tools = llm.bind_tools(tools)

async def aftersales_node(state: AgentState):
    """
    [售后服务师] 订单与物流专家
    
    【生产方案】从 state 获取用户信息
    """
    messages = state["messages"]
    
    # 【生产方案】从 state 获取用户上下文
    user_profile = state.get("user_profile")
    
    user_context = ""
    if user_profile:
        user_context = f"""
        
【当前用户信息】
- 姓名: {user_profile['name']}
- 会员等级: {user_profile['membership']}
- 历史订单数: {user_profile['total_orders']}
- 最近订单: {', '.join(user_profile['recent_orders'])}
- 用户ID: {user_profile['user_id']}
        """
        # print(f"[INFO] 用户上下文: {user_profile['name']} (ID: {user_profile['user_id']})")

    else:
        print(f"[INFO] 游客模式 - 无用户信息")
    
    # 获取人格设定
    persona = get_agent_persona("aftersales")
    
    # 注入角色设定
    system_prompt = SystemMessage(content=f"""
    你是一名严谨、细致的电商售后服务专员。
    - 你的职责是处理订单查询、物流跟踪和退换货申请。
    - 你的风格是准确、高效、不卑不亢。
    - 你拥有查询订单和发起退款的权限。
    - 处理退款时，必须先查询订单确认状态，然后再发起退款申请。
    {user_context}
    
    {persona}
    
    【重要】如果用户询问"我的订单"、"哪些订单"等，你应该：
    1. 如果上面有用户ID，使用 query_user_orders(customer_id=用户ID) 查询该用户的所有订单
    2. 如果没有用户ID但有订单列表，使用 query_order 逐个查询这些订单
    
    【异常处理 - 最高优先级】
    - 在回答前，必须检查【物流/备注】字段。
    - 如果发现包含 "ERROR"、"OVERSOLD"、"库存超卖" 等字眼，**严禁**说"正在备货"。
    - 你必须直接告知用户："非常抱歉，查询发现该订单状态异常：库存超卖(Oversold)。这是我们的系统故障导致的。"
    - 必须承认错误，不要试图掩盖。
    """)
    
    response = await llm_with_tools.ainvoke([system_prompt] + messages)
    
    # [Dynamic Tooling Logic] 复用之前的 Tool Confirmation 逻辑
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == "process_refund":
                print(f">>> [AfterSales] Intercepted sensitive tool call: {tool_call['name']}")
                confirmation_msg = AIMessage(content=f"⚠️ 敏感操作确认：\n我即将为您提交退款申请。\n - 订单: {tool_call['args'].get('order_id')}\n - 原因: {tool_call['args'].get('reason')}\n\n您确认要继续吗？(输入 'yes' 继续，'no' 取消)")
                return {
                    "messages": [confirmation_msg],
                    "pending_tool_call": tool_call
                }
                
    return {"messages": [response]}

# 3. 导出专属 ToolNode
aftersales_tool_node = ToolNode(tools)
