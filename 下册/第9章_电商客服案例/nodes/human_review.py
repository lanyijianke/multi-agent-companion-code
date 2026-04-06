import uuid
from datetime import datetime
from state import AgentState
from database.schema import SessionLocal, Ticket
from langchain_core.messages import AIMessage, HumanMessage
import structlog

logger = structlog.get_logger()

def human_review_node(state: AgentState):
    """人工审核节点
    
    1. 检查是否有 'refund_approved' 标记 (由 update_state 注入)。
    2. 如果没有，说明是初次进入，创建工单。
    3. 如果有，说明是人工处理后恢复，更新工单。
    """
    context = state.get("dialog_context", {})
    customer_id = context.get("customer_id", "unknown")
    intent = context.get("intent", "general_issue")
    
    # 检查人工决策标记 (通过 graph.update_state 注入)
    human_decision = state.get("human_decision")
    pending_tool_call = state.get("pending_tool_call")

    db = SessionLocal()
    try:
        # === 场景A: 动态工具确认 (Dynamic Tooling) ===
        if pending_tool_call:
            if human_decision in ["yes", "approve"]:
                # 用户确认执行：
                # 我们需要手动构造一个 ToolMessage 来"欺骗"图，让它以为工具已经执行了？
                # 不，更简单的做法是：构造一个 AIMessage 包含 tool_calls，再次发给 ToolNode
                # 但由于我们之前那个 AIMessage 被拦截了没有发出去（或者只发了确认文本）
                # 所以这里我们需要构造一个带 tool_calls 的 AIMessage
                
                logger.info("tool_confirmed", tool=pending_tool_call["name"])
                
                # 构造包含 tool_calls 的 AIMessage
                # 注意：tool_calls 必须是 list
                # 关键修复：这里的 ID 必须唯一，否则 add_messages 可能去重
                msg = AIMessage(content="", tool_calls=[pending_tool_call], id=str(uuid.uuid4()))
                return {"messages": [msg], "pending_tool_call": None, "human_decision": None}
                
            elif human_decision == "no":
                logger.info("tool_rejected", tool=pending_tool_call["name"])
                return {
                    "messages": [AIMessage(content="好的，已为您取消该操作。")], 
                    "pending_tool_call": None, 
                    "human_decision": None
                }
        
        # === 场景B: 传统的人工介入 (Sentiment/Intent) ===
        if human_decision:
            # ... (原有逻辑保持不变)
            # 找到最近的一个 open 工单并关闭
            ticket_id = "UNKNOWN"
            latest_ticket = db.query(Ticket).filter(
                Ticket.customer_id == customer_id,
                Ticket.status == "open"
            ).order_by(Ticket.created_at.desc()).first()
            
            if latest_ticket:
                latest_ticket.status = "resolved"
                latest_ticket.resolution = human_decision
                db.commit()
                ticket_id = latest_ticket.ticket_id
            
            if human_decision == "approve":
                return {"messages": [AIMessage(content=f"[系统通知] 工单 {ticket_id} 已由人工客服审核通过。")]}
            else:
                return {"messages": [AIMessage(content=f"[系统通知] 工单 {ticket_id} 经人工审核未通过。")]}
        
        else:
            # === 阶段1: 初次进入，创建工单 ===
            # ... (原有逻辑保持不变)
            ticket_id = f"TKT_{uuid.uuid4().hex[:6].upper()}"
            new_ticket = Ticket(
                ticket_id=ticket_id,
                customer_id=customer_id,
                issue_type=intent,
                description=state["messages"][-1].content[:200],
                status="open",
                created_at=datetime.now().isoformat()
            )
            db.add(new_ticket)
            db.commit()
            
            logger.info("ticket_created", ticket_id=ticket_id)
            return {"messages": [AIMessage(content=f"已为您创建工单 {ticket_id}，正在转接人工客服...")]}
            
    except Exception as e:
        logger.error("ticket_system_error", error=str(e))
        return {"messages": [AIMessage(content="系统繁忙，请稍后再试。")]}
    finally:
        db.close()
            
