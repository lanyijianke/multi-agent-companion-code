from langchain_core.tools import tool
import structlog

logger = structlog.get_logger()

@tool
def issue_coupon(user_id: str, amount: int, reason: str):
    """
    发放无门槛优惠券给用户。
    
    Args:
        user_id: 用户ID (e.g. U001)
        amount: 金额（人民币元），必须是整数
        reason: 发放原因（如：致歉补偿、活动赠送）
    """
    logger.info("marketing_tool_call", tool="issue_coupon", user_id=user_id, amount=amount, reason=reason)
    
    # 模拟业务逻辑：金额大于 50 需要人工审核
    # 但工具本身只负责提交申请，真正的 HITL 逻辑在 Graph 的路由层处理
    
    return {
        "status": "SUBMITTED",
        "coupon_id": f"CPN_{amount}_{user_id}",
        "amount": amount,
        "message": f"已提交 {amount}元 优惠券申请。大额优惠券需人工审核通过后到账。"
    }
