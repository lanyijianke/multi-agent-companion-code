from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from state import AgentState
from utils.model_factory import get_chat_model
from utils.user_system import format_user_context  # 【New】Import format_user_context

# 初始化大模型
llm = get_chat_model(temperature=0.7) # 澄清对话可以更有亲和度，稍微调高一点随机性

clarify_prompt = ChatPromptTemplate.from_template(
    """你是一名专业的电商导购助手。目前用户发出了一条指令，但由于信息不足，系统识别到的意图存在模糊性。
    你的任务是：根据对话历史和系统初步识别的意图，写一句亲切、专业的话来询问用户，引导其进一步细化需求。

    【系统初步识别】
    - 潜在意图: {intent}
    - 识别准确率: {confidence}
    
    【执行策略】
    - 如果意图是 'query_order'，询问是想查单还是处理具体售后。
    - 如果意图是 'refund'，询问是想退钱还是想了解退货政策。
    - 话术要体现出"为了更好地为您提供服务"的温情，不要生硬。
    - 尽量提供 2-3 个具体的选项供用户回复。

    【用户画像上下文】
    {user_context}

    【当前对话历史】
    {messages}

    请直接输出你生成的询问话术，不需要任何解释。
    """
)

async def intent_clarifier_node(state: AgentState):
    """
    在生产环境中，澄清节点的作用是：
    1. 承认模糊性：礼貌地告诉用户系统没完全听懂。
    2. 给出选项：减少用户的认知负荷（Cognitive Load）。
    3. 风格对齐：保持品牌一致的语气。
    """
    messages = state["messages"]
    dialog_context = state.get("dialog_context", {})
    intent = dialog_context.get("intent", "未知")
    confidence = dialog_context.get("confidence", 0.0)
    
    # 调用 大模型 生成个性化询问
    user_context = format_user_context(state.get("user_profile"))
    
    chain = clarify_prompt | llm
    response = await chain.ainvoke({
        "intent": intent,
        "confidence": confidence,
        "messages": messages[-3:], # 只看最近几轮上下文
        "user_context": user_context # 【New】Pass context
    })
    
    return {
        "messages": [AIMessage(content=response.content)]
    }
