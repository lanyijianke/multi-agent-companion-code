from database.schema import init_db, SessionLocal, Order

def seed_data():
    """初始化模拟数据"""
    init_db()
    
    db = SessionLocal()
    # 检查是否已有数据
    if db.query(Order).first():
        db.close()
        return

    # 插入模拟订单 - 关联到用户
    orders = [
        Order(order_id="ORDER_001", customer_id="U001", status="shipped", item="iPhone 16 Pro", price=6999.0, logistics_info="2025-01-20 已发货\n2025-01-23 已签收"),
        Order(order_id="ORDER_002", customer_id="U001", status="pending", item="AirPods Pro 2", price=1899.0, logistics_info="正在等待揽收"),
        # 【新增】演示场景专用 - 库存超卖订单
        Order(order_id="ORDER_CRISIS_001", customer_id="U001", status="pending", item="iPhone 17 Pro", price=7999.0, logistics_info="ERROR: OVERSOLD_INVENTORY_FAILURE"),
        
        # 李四(U002)的订单 - 普通会员
        Order(order_id="ORDER_003", customer_id="U002", status="delivered", item="MacBook Air M2", price=8999.0, logistics_info="已签收"),
        # 王五(U003)的订单 - 金卡会员（最多订单）
        Order(order_id="ORDER_004", customer_id="U003", status="delivered", item="iPad Pro 12.9", price=6799.0, logistics_info="已签收"),
        Order(order_id="ORDER_005", customer_id="U003", status="shipped", item="Apple Watch Ultra", price=6299.0, logistics_info="运输中"),
        Order(order_id="ORDER_006", customer_id="U003", status="pending", item="Mac Studio", price=14999.0, logistics_info="备货中"),
    ]
    
    db.add_all(orders)
    db.commit()
    print(">> Mock Database seeded successfully.")
    db.close()

if __name__ == "__main__":
    seed_data()
