from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode
from state import AgentState
from utils.model_factory import get_chat_model
# 投诉专员目前暂时没有特定的"投诉系统工具"，主要靠话术和转人工
# 但它可以查政策来安抚用户
from tools.rag_tool import lookup_policy
from utils.personality import get_agent_persona

from tools.marketing_tool import issue_coupon
from tools.product_tool import check_inventory

tools = [lookup_policy, issue_coupon, check_inventory]

llm = get_chat_model(temperature=0.5) # 需要高情商，温度稍高
llm_with_tools = llm.bind_tools(tools)

async def complaint_node(state: AgentState):
    """[投诉处理师] 情绪安抚与问题升级专家"""
    messages = state["messages"]
    
    # 获取人格设定
    persona = get_agent_persona("complaint")
    
    # 注入角色设定
    system_prompt = SystemMessage(content=f"""
    你是一名极具同理心的投诉处理专员。
    - 你的首要任务是平息客户怒气，让他们感到被重视。
    - 认真倾听用户的问题，并代表公司致歉。
    - 只有在遇到【库存超卖】、【物流严重延误(>3天)】等重大商家责任事故时，你才被授权申请【大额优惠券】(issue_coupon)作为赔偿。
    - 赔偿标准：通常为 200元 无门槛优惠券。
    - 在处理缺货危机时，你应该主动查询（check_inventory）是否有高阶产（如 Pro Max）有现货，并建议用户"使用优惠券补差价升杯"。
    - 如果你觉得问题很严重，或者用户明确要求，请引导他们等待人工经理接入。
    - 你的风格是诚恳、严肃、负责。
    
    {persona}
    """)
    
    response = await llm_with_tools.ainvoke([system_prompt] + messages)
    return {"messages": [response]}

# 3. 导出专属 ToolNode
complaint_tool_node = ToolNode(tools)
