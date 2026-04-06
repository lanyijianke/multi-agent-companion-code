"""
大模型成本追踪工具

【教学目的】
- 培养成本意识：不同操作的成本差异
- 了解 Token 计数的基本原理
- 为后续学习成本优化打基础

【注意事项】
- 基于 tiktoken 估算，与实际计费可能有 5-10% 偏差
- 价格基于 2026年1月 VolcEngine/SiliconFlow 公开定价
- 生产环境应调用厂商 API 获取精确计费
"""

import tiktoken
from typing import Dict, List, Optional


class CostTracker:
    """简单的成本追踪工具"""
    
    # 价格表（单位：人民币/1K tokens）
    # 数据来源：VolcEngine、SiliconFlow 官网价格
    PRICES = {
        # 大模型 模型
        # 【New】User provided pricing (2026-01-26)
        # Input: 0.8 / 1M = 0.0008 / 1K
        # Output: 2.0 / 1M = 0.002 / 1K
        "doubao-seed-1-8-251228": {"input": 0.0008, "output": 0.002},
        
        # Embedding 模型 (Free)
        "bge-m3": {"embedding": 0},
        "bge-large-zh": {"embedding": 0},
    }
    
    def __init__(self):
        # 使用 OpenAI 的 tokenizer（适用于大多数模型）
        try:
            self.encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # 降级：如果 tiktoken 不可用，使用粗略估算
            self.encoding = None
        
        self.total_cost = 0.0
        self.operations: List[Dict] = []
    
    def _count_tokens(self, text: str) -> int:
        """计算文本的 token 数量"""
        if self.encoding:
            return len(self.encoding.encode(str(text)))
        else:
            # 粗略估算：中文 ~1.5 字符/token，英文 ~4 字符/token
            # 这里简化为平均 2 字符/token
            return len(str(text)) // 2
    
    def track_llm_call(
        self, 
        model: str, 
        input_text: str, 
        output_text: str,
        metadata: Optional[Dict] = None
    ) -> float:
        """
        追踪 大模型 调用成本
        
        Args:
            model: 模型名称（如 "doubao-pro-4k"）
            input_text: 输入文本（提示词）
            output_text: 输出文本（生成内容）
            metadata: 额外元数据（可选）
        
        Returns:
            本次调用的成本（人民币）
        """
        input_tokens = self._count_tokens(input_text)
        output_tokens = self._count_tokens(output_text)
        
        # 查找价格
        if model not in self.PRICES:
            # 未知模型，使用默认价格
            price_info = {"input": 0.001, "output": 0.002}
        else:
            price_info = self.PRICES[model]
        
        # 计算成本
        cost = (
            input_tokens / 1000 * price_info.get("input", 0) +
            output_tokens / 1000 * price_info.get("output", 0)
        )
        
        # 记录操作
        self.operations.append({
            "type": "llm_call",
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
            "metadata": metadata or {}
        })
        
        self.total_cost += cost
        return cost
    
    def track_embedding_call(
        self, 
        model: str, 
        text: str,
        metadata: Optional[Dict] = None
    ) -> float:
        """
        追踪 Embedding 调用成本
        
        Args:
            model: Embedding 模型名称
            text: 输入文本
            metadata: 额外元数据
        
        Returns:
            本次调用的成本（人民币）
        """
        tokens = self._count_tokens(text)
        
        # 查找价格
        if model not in self.PRICES:
            price_info = {"embedding": 0.0002}
        else:
            price_info = self.PRICES[model]
        
        cost = tokens / 1000 * price_info.get("embedding", 0)
        
        # 记录操作
        self.operations.append({
            "type": "embedding_call",
            "model": model,
            "tokens": tokens,
            "cost": cost,
            "metadata": metadata or {}
        })
        
        self.total_cost += cost
        return cost
    
    def get_summary(self) -> str:
        """生成成本摘要"""
        if not self.operations:
            return "💰 成本统计: 暂无调用记录"
        
        lines = []
        lines.append(f"💰 总成本: ¥{self.total_cost:.4f}")
        
        # 统计各模型成本
        cost_by_model = {}
        for op in self.operations:
            model = op["model"]
            cost_by_model[model] = cost_by_model.get(model, 0) + op["cost"]
        
        lines.append("\n按模型分类:")
        for model, cost in sorted(cost_by_model.items(), key=lambda x: -x[1]):
            lines.append(f"  - {model}: ¥{cost:.4f}")
        
        # 统计调用次数
        llm_calls = sum(1 for op in self.operations if op["type"] == "llm_call")
        embedding_calls = sum(1 for op in self.operations if op["type"] == "embedding_call")
        
        lines.append(f"\n调用次数:")
        lines.append(f"  - LLM 调用: {llm_calls}次")
        lines.append(f"  - Embedding 调用: {embedding_calls}次")
        
        # 平均成本
        avg_cost = self.total_cost / len(self.operations)
        lines.append(f"  - 平均每次: ¥{avg_cost:.4f}")
        
        return "\n".join(lines)
    
    def get_optimization_tips(self) -> List[str]:
        """根据使用情况给出成本优化建议"""
        tips = []
        
        # 检查是否有高成本模型调用
        expensive_calls = [
            op for op in self.operations 
            if op.get("type") == "llm_call" and op.get("cost", 0) > 0.01
        ]
        
        if expensive_calls:
            tips.append(
                "💡 发现高成本调用。建议：\n"
                "   - 对于简单任务（如意图分类），考虑使用 doubao-lite-4k\n"
                "   - 压缩提示词，移除不必要的示例\n"
                "   - 缓存常见问题的回答"
            )
        
        # 检查 Token 使用效率
        llm_ops = [op for op in self.operations if op.get("type") == "llm_call"]
        if llm_ops:
            avg_input = sum(op["input_tokens"] for op in llm_ops) / len(llm_ops)
            if avg_input > 1000:
                tips.append(
                    "💡 输入 Token 较多。建议：\n"
                    "   - 限制对话历史长度（如：最近5轮）\n"
                    "   - 使用摘要压缩长对话"
                )
        
        if not tips:
            tips.append("✅ Token 使用合理，暂无优化建议")
        
        return tips


# 全局单例
_global_cost_tracker = None


def get_global_cost_tracker() -> CostTracker:
    """获取全局成本追踪器（单例模式）"""
    global _global_cost_tracker
    if _global_cost_tracker is None:
        _global_cost_tracker = CostTracker()
    return _global_cost_tracker


def reset_cost_tracker():
    """重置全局追踪器（用于测试）"""
    global _global_cost_tracker
    _global_cost_tracker = CostTracker()
