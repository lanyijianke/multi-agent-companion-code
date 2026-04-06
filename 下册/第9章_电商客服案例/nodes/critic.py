from state import AgentState
from utils.model_factory import get_chat_model

llm = get_chat_model(temperature=0)

def critic_node(state: AgentState):
    """[自我反思] 评论家节点：并在每次响应后进行质量打分"""
    messages = state["messages"]
    ai_response = messages[-1]
    
    # 只有 AI 回复才需要点评
    if ai_response.type != "ai":
        return {}
        
    prompt = f"""
    你是一名严格的质检员。请对以下客服回复进行打分 (0-10分) 和点评。
    评价维度：
    1. 准确性 (Accuracy): 信息是否准确
    2. 礼貌度 (Politeness): 语气是否亲切
    3. 规范性 (Compliance): 是否符合客服SOP
    
    客服回复: "{ai_response.content}"
    
    请输出纯 JSON 格式：{{ "score": 9, "comment": "..." }}
    """
    
    try:
        response = llm.invoke(prompt)
        # 这里为了演示简单，不做严格的 JSON Parser 解析，实际生产应该用 with_structured_output
        print(f"\n>>> [Critic] Quality Check: {response.content}")
        return {"critic_score": {"raw": response.content}}
    except Exception:
        return {}
