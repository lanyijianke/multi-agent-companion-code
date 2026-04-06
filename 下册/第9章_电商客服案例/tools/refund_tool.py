import uuid
import structlog
from datetime import datetime
from langchain_core.tools import tool

logger = structlog.get_logger()

@tool
def process_refund(order_id: str, reason: str):
    """提交退款申请。
    
    注意：此工具会触发资金变动，必须经过人工确认后才能调用。
    
    Args:
        order_id: 订单编号
        reason: 退款原因
    """
    transaction_id = f"TXN_{uuid.uuid4().hex[:8].upper()}"
    timestamp = datetime.now().isoformat()
    
    # 使用结构化日志记录关键操作
    logger.info("payment_gateway_request", 
                action="refund", 
                order_id=order_id, 
                reason=reason, 
                transaction_id=transaction_id)
    
    # 模拟简单的文件持久化流水
    try:
        with open("transactions.log", "a") as f:
            f.write(f"[{timestamp}] {transaction_id} | REFUND | {order_id} | {reason}\n")
    except Exception:
        pass

    return {
        "status": "SUCCESS",
        "transaction_id": transaction_id,
        "message": "退款申请已提交至支付网关，等待银行处理。",
        "estimated_arrival": "1-3个工作日"
    }
