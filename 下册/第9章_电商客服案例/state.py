from typing import Annotated, Optional, TypedDict, Literal, Dict
from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages

# 定义对话上下文结构，用于存储结构化业务数据
class DialogContext(TypedDict):
    customer_id: Optional[str]  # 客户ID
    intent: Optional[str]       # 识别到的意图
    sentiment: Optional[str]    # 客户情绪
    refund_status: Optional[str] # 退款状态
    order_id: Optional[str]     # 订单号
    confidence: Optional[float] # 【新增】意图识别置信度 (0.0 - 1.0)
    needs_clarification: Optional[bool] # 【新增】是否需要用户澄清意图
    next_node: Optional[Literal["presales", "aftersales", "complaint", "human_review", "intent_clarify", "end"]] # 【新增】语义路由决策
    routing_reason: Optional[str] # 【新增】路由原因

# 定义主状态
class AgentState(TypedDict):
    # 消息列表，使用 add_messages reducer 实现追加更新
    messages: Annotated[list[AnyMessage], add_messages]
    # 业务上下文，每次更新会覆盖旧值
    dialog_context: DialogContext
    # 【新增】用户画像信息（生产方案）
    user_profile: Optional[Dict]
    # 人工决策结果 (用于 HITL 恢复)
    human_decision: Optional[str]
    # 对话摘要 (长短期记忆)
    summary: Optional[str]
    # 批评家打分 (自我评估)
    critic_score: Optional[dict]
    # 待确认的工具调用 (动态交互)
    pending_tool_call: Optional[dict]
    # 循环计数器 (防止无限循环消耗Token)
    loop_count: Optional[int]

