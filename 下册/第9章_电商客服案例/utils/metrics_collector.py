"""
简单的指标收集器

【教学目的】
- 演示如何在不侵入业务逻辑的情况下收集关键指标
- 培养监控意识：了解哪些指标值得关注
- 为后续学习可观测性打下基础

【使用方式】
from utils.metrics_collector import get_global_metrics

metrics = get_global_metrics()
metrics.increment("intent", "refund")
metrics.record_timing("coordinator_analysis", 125.5)
print(metrics.get_summary())
"""

from collections import defaultdict
from typing import Dict, List
import time


class MetricsCollector:
    """轻量级指标收集器（内存存储）"""
    
    def __init__(self):
        # 计数型指标 {category: {metric: count}}
        self.counters: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        # 耗时记录 [{operation, duration_ms, timestamp}]
        self.timings: List[Dict] = []
        
        # 会话开始时间
        self.session_start = time.time()
    
    def increment(self, category: str, metric: str, value: int = 1):
        """
        增量指标（如：调用次数、分类统计）
        
        示例:
            metrics.increment("intent", "refund")  # 退款意图 +1
            metrics.increment("sentiment", "negative")  # 负面情绪 +1
            metrics.increment("tool_call", "query_order")  # 订单查询 +1
        """
        self.counters[category][metric] += value
    
    def record_timing(self, operation: str, duration_ms: float):
        """
        记录操作耗时
        
        示例:
            start = time.time()
            result = some_operation()
            metrics.record_timing("operation_name", (time.time() - start) * 1000)
        """
        self.timings.append({
            "operation": operation,
            "duration_ms": duration_ms,
            "timestamp": time.time()
        })
    
    def get_summary(self) -> str:
        """生成人类可读的统计摘要"""
        lines = []
        
        # 会话时长
        session_duration = time.time() - self.session_start
        lines.append(f"会话时长: {session_duration:.1f}秒\n")
        
        # 意图分布
        if "intent" in self.counters:
            lines.append("📋 意图分布:")
            for intent, count in sorted(self.counters["intent"].items(), key=lambda x: -x[1]):
                lines.append(f"  - {intent}: {count}次")
            lines.append("")
        
        # 情感分布
        if "sentiment" in self.counters:
            lines.append("😊 情感分布:")
            for sentiment, count in sorted(self.counters["sentiment"].items(), key=lambda x: -x[1]):
                emoji = {"positive": "😊", "neutral": "😐", "negative": "😞"}.get(sentiment, "❓")
                lines.append(f"  {emoji} {sentiment}: {count}次")
            lines.append("")
        
        # Tool 调用统计
        if "tool_call" in self.counters:
            lines.append("🔧 Tool调用:")
            total_calls = sum(self.counters["tool_call"].values())
            for tool, count in sorted(self.counters["tool_call"].items(), key=lambda x: -x[1]):
                lines.append(f"  - {tool}: {count}次")
            lines.append(f"  总计: {total_calls}次\n")
        
        # 人工介入统计
        if "escalation" in self.counters:
            lines.append("👤 人工介入:")
            total_escalations = sum(self.counters["escalation"].values())
            for reason, count in self.counters["escalation"].items():
                lines.append(f"  - {reason}: {count}次")
            lines.append(f"  总计: {total_escalations}次\n")
        
        # 耗时统计
        if self.timings:
            lines.append("⏱️  性能统计:")
            
            # 按操作类型分组
            timing_by_op = defaultdict(list)
            for record in self.timings:
                timing_by_op[record["operation"]].append(record["duration_ms"])
            
            for operation, durations in timing_by_op.items():
                avg_duration = sum(durations) / len(durations)
                max_duration = max(durations)
                lines.append(f"  - {operation}:")
                lines.append(f"    平均: {avg_duration:.0f}ms | 最大: {max_duration:.0f}ms | 次数: {len(durations)}")
            lines.append("")
        
        return "\n".join(lines)
    
    def get_raw_data(self) -> Dict:
        """获取原始数据（用于导出或进一步分析）"""
        return {
            "counters": dict(self.counters),
            "timings": self.timings,
            "session_duration": time.time() - self.session_start
        }


# 全局单例
_global_metrics = None


def get_global_metrics() -> MetricsCollector:
    """获取全局指标收集器（单例模式）"""
    global _global_metrics
    if _global_metrics is None:
        _global_metrics = MetricsCollector()
    return _global_metrics


def reset_metrics():
    """重置全局指标（用于测试）"""
    global _global_metrics
    _global_metrics = MetricsCollector()
