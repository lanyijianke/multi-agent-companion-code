from langchain_core.tools import tool

@tool
def check_inventory(product_name: str):
    """
    查询商品的实时库存状态。
    
    Args:
        product_name: 商品名称或关键词 (e.g. "iPhone 17 Pro")
    """
    # 演示专用 Mock 逻辑
    name = product_name.lower()
    
    if "pro max" in name:
        return "【查询结果】iPhone 17 Pro Max: [有货] (库存充足) - 价格: ¥8999 - 支持次日达"
    
    if "iphone 17 pro" in name:
        return "【查询结果】iPhone 17 Pro: [无货] (OVERSOLD_ERROR) - 预计补货时间: 未知"
        
    if "airpods" in name:
         return "【查询结果】AirPods Pro 2: [有货] - 价格: ¥1899"
         
    return f"【查询结果】{product_name}: 库存状态正常"
