from langchain_core.tools import tool
from database.schema import SessionLocal, Order

@tool
def query_order(order_id: str):
    """根据订单号查询订单状态和详情。
    
    Args:
        order_id: 订单编号 (例如: ORDER_001)
    """
    db = SessionLocal()
    try:
        # 使用 SQLAlchemy 进行查询
        order = db.query(Order).filter(Order.order_id == order_id).first()
        
        if order:
            result = f"查询结果：\n商品: {order.item}\n状态: {order.status}\n金额: ¥{order.price}"
            # 显示物流详情
            if order.logistics_info:
                result += f"\n物流/备注: {order.logistics_info}"
            
            # 如果有客户ID，也显示
            if hasattr(order, 'customer_id') and order.customer_id:
                result += f"\n客户: {order.customer_id}"
            return result
        else:
            return f"未找到订单: {order_id}"
    except Exception as e:
        return f"查询出错: {str(e)}"
    finally:
        db.close()


@tool  
def query_user_orders(customer_id: str):
    """查询指定用户的所有订单。
    
    Args:
        customer_id: 用户ID (例如: U001)
    """
    db = SessionLocal()
    try:
        # 查询该用户的所有订单
        orders = db.query(Order).filter(Order.customer_id == customer_id).all()
        
        if orders:
            result = f"用户 {customer_id} 的订单列表：\n"
            for order in orders:
                result += f"\n订单号: {order.order_id}\n"
                result += f"  商品: {order.item}\n"
                result += f"  状态: {order.status}\n"
                result += f"  金额: ¥{order.price}\n"
            return result
        else:
            return f"未找到用户 {customer_id} 的订单"
    except Exception as e:
        return f"查询出错: {str(e)}"
    finally:
        db.close()
