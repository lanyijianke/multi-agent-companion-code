"""
成本追踪器

基于 tiktoken 估算 Token 消耗和成本
"""
import time
from typing import Dict, Optional
from dataclasses import dataclass, field


@dataclass
class CostRecord:
    """单次调用成本记录"""
    model: str
    input_tokens: int
    output_tokens: int
    cost_rmb: float
    timestamp: float = field(default_factory=time.time)


class CostTracker:
    """
    成本追踪器
    
    追踪 大模型 调用的 Token 消耗和成本
    """
    
    # 定价参考 (元/千token)
    PRICING = {
        "doubao-pro-4k": {"input": 0.0008, "output": 0.002},
        "doubao-lite-4k": {"input": 0.0003, "output": 0.0006},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        "gpt-4o": {"input": 0.005, "output": 0.015},
        "default": {"input": 0.001, "output": 0.002}
    }
    
    def __init__(self):
        self.records: list[CostRecord] = []
        self.start_time = time.time()
    
    def estimate_tokens(self, text: str) -> int:
        """
        估算文本的 Token 数量
        
        简单估算规则：
        - 中文：约1.5字符/token
        - 英文：约4字符/token
        """
        # 简单估算：中英文混合按2.5字符/token计算
        return max(1, len(text) // 2)
    
    def record(
        self,
        model: str,
        input_text: str,
        output_text: str
    ) -> CostRecord:
        """
        记录一次调用的成本
        
        Args:
            model: 模型名称
            input_text: 输入文本
            output_text: 输出文本
            
        Returns:
            成本记录
        """
        input_tokens = self.estimate_tokens(input_text)
        output_tokens = self.estimate_tokens(output_text)
        
        # 获取定价
        pricing = self.PRICING.get(model, self.PRICING["default"])
        cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1000
        
        record = CostRecord(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_rmb=cost
        )
        self.records.append(record)
        
        return record
    
    def get_total_cost(self) -> float:
        """获取总成本（元）"""
        return sum(r.cost_rmb for r in self.records)
    
    def get_total_tokens(self) -> Dict[str, int]:
        """获取总 Token 消耗"""
        return {
            "input": sum(r.input_tokens for r in self.records),
            "output": sum(r.output_tokens for r in self.records)
        }
    
    def get_cost_by_model(self) -> Dict[str, float]:
        """按模型分类的成本"""
        costs: Dict[str, float] = {}
        for r in self.records:
            costs[r.model] = costs.get(r.model, 0) + r.cost_rmb
        return costs
    
    def print_summary(self):
        """打印成本汇总"""
        total_cost = self.get_total_cost()
        total_tokens = self.get_total_tokens()
        cost_by_model = self.get_cost_by_model()
        duration = time.time() - self.start_time
        
        print("\n" + "=" * 50)
        print("💰 成本统计报告")
        print("=" * 50)
        print(f"\n📊 总成本: ¥{total_cost:.4f}")
        print(f"📊 Token 消耗: 输入 {total_tokens['input']:,} + 输出 {total_tokens['output']:,}")
        print(f"⏱️  运行时长: {duration:.1f} 秒")
        
        if cost_by_model:
            print("\n按模型分类:")
            for model, cost in cost_by_model.items():
                print(f"  - {model}: ¥{cost:.4f}")
        
        print(f"\n调用次数: {len(self.records)}")
        if self.records:
            avg_cost = total_cost / len(self.records)
            print(f"平均每次: ¥{avg_cost:.4f}")
        
        # 优化建议
        print("\n💡 优化建议:")
        if total_tokens["input"] > 10000:
            print("  - 输入 Token 较多，考虑精简 Prompt")
        if len(self.records) > 10:
            print("  - 调用次数较多，考虑合并请求或使用缓存")
        if total_cost < 0.1:
            print("  ✅ 成本控制良好")


# 全局实例
_global_tracker: Optional[CostTracker] = None


def get_global_tracker() -> CostTracker:
    """获取全局成本追踪器"""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = CostTracker()
    return _global_tracker


if __name__ == "__main__":
    # 测试成本追踪
    tracker = CostTracker()
    
    # 模拟几次调用
    tracker.record("doubao-pro-4k", "这是一个测试输入" * 10, "这是输出结果" * 5)
    tracker.record("doubao-pro-4k", "另一个输入" * 20, "另一个输出" * 10)
    
    tracker.print_summary()
