from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode
from state import AgentState
from utils.model_factory import get_chat_model
from tools.rag_tool import lookup_policy
from utils.personality import get_agent_persona

# 1. 定义工具集: 售前只允许查询知识库 (政策、商品信息)
from tools.product_tool import check_inventory

# 1. 定义工具集: 售前只允许查询知识库 (政策、商品信息)
tools = [lookup_policy, check_inventory]
# (未来可以添加 query_product, recommend_product 等)

# 2. 构建模型
llm = get_chat_model(temperature=0.3) # 售前可以稍有创造性
llm_with_tools = llm.bind_tools(tools)

async def presales_node(state: AgentState):
    """[售前咨询师] 商品专家与导购顾问"""
    messages = state["messages"]
    
    # 注入角色设定
    persona = get_agent_persona("presales")
    system_prompt = SystemMessage(content=f"""
    你是一名专业、友好的电商售前咨询师。
    - 你的职责是解答用户关于商品、促销、政策和配送时效的疑问。
    - 你的风格是清晰、简洁、专业。
    - 你可以使用工具查询知识库获取政策信息。
    - 你可以使用 check_inventory 工具查询商品实时库存（支持查询 Pro/Pro Max 等型号）。
    - ⛔️ 你无权处理：退款、订单状态查询、投诉。如果用户询问这些，请简洁地告知用户联系售后专员。
    
    {persona}
    """)
    
    # 临时插入 System Prompt
    response = await llm_with_tools.ainvoke([system_prompt] + messages)
    return {"messages": [response]}

# 3. 导出专属 ToolNode
presales_tool_node = ToolNode(tools)
