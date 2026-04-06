from langchain_core.messages import SystemMessage, RemoveMessage
from state import AgentState
from utils.model_factory import get_chat_model

llm = get_chat_model(temperature=0)

def summarize_conversation(state: AgentState):
    """[高级记忆] 对话摘要节点
    
    当消息数量过多时，将早期的对话压缩成 summary，并删除旧消息。
    """
    messages = state["messages"]
    existing_summary = state.get("summary", "")
    
    # 策略：如果消息超过 6 条 (演示用，生产环境一般设 20-50)，触发总结
    if len(messages) > 6:
        print("[Memory] Triggering summarization...")
        
        # 提取需要总结的消息 (排除最后 2 条，保留最新的上下文)
        summary_target = messages[:-2]
        
        summary_prompt = (
            f"请将以下对话总结为一个精炼的段落，保留关键事实（如订单号、用户意图、已发生的操作）。\n\n"
            f"当前已有摘要: {existing_summary}\n\n"
            f"新增对话:\n{summary_target}"
        )
        
        response = llm.invoke(summary_prompt)
        new_summary = response.content
        
        # 构造删除操作：删除被总结的消息
        delete_messages = [RemoveMessage(id=m.id) for m in summary_target]
        
        # 更新 Summary，并删除旧消息
        return {"summary": new_summary, "messages": delete_messages}
    
    return {"messages": []}
