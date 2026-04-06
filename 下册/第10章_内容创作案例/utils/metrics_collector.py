"""
指标收集器

收集和统计系统运行指标
"""
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class TimingRecord:
    """计时记录"""
    operation: str
    duration_ms: float
    timestamp: float = field(default_factory=time.time)


class MetricsCollector:
    """
    指标收集器
    
    收集：
    - 操作耗时统计
    - 智能体调用次数
    - 任务完成情况
    """
    
    def __init__(self):
        self.timing_records: List[TimingRecord] = []
        self.agent_calls: Dict[str, int] = defaultdict(int)
        self.task_status: Dict[str, str] = {}
        self.start_time = time.time()
    
    def time_operation(self, operation: str):
        """
        计时上下文管理器
        
        使用示例:
            with metrics.time_operation("research"):
                result = researcher.run()
        """
        return _TimingContext(self, operation)
    
    def record_timing(self, operation: str, duration_ms: float):
        """记录操作耗时"""
        self.timing_records.append(TimingRecord(operation, duration_ms))
    
    def record_agent_call(self, agent_name: str):
        """记录智能体调用"""
        self.agent_calls[agent_name] += 1
    
    def record_task_status(self, task_name: str, status: str):
        """记录任务状态"""
        self.task_status[task_name] = status
    
    def get_timing_stats(self) -> Dict[str, Dict[str, float]]:
        """获取耗时统计"""
        stats: Dict[str, List[float]] = defaultdict(list)
        for r in self.timing_records:
            stats[r.operation].append(r.duration_ms)
        
        return {
            op: {
                "avg_ms": sum(times) / len(times),
                "max_ms": max(times),
                "min_ms": min(times),
                "count": len(times)
            }
            for op, times in stats.items()
        }
    
    def print_summary(self):
        """打印指标汇总"""
        duration = time.time() - self.start_time
        timing_stats = self.get_timing_stats()
        
        print("\n" + "=" * 50)
        print("📊 运行指标报告")
        print("=" * 50)
        print(f"\n⏱️  总运行时长: {duration:.1f} 秒")
        
        if self.agent_calls:
            print("\n🤖 智能体调用次数:")
            for agent, count in sorted(self.agent_calls.items()):
                print(f"  - {agent}: {count} 次")
        
        if timing_stats:
            print("\n⏱️  性能统计:")
            for op, stats in timing_stats.items():
                print(f"  - {op}:")
                print(f"    平均: {stats['avg_ms']:.0f}ms | "
                      f"最大: {stats['max_ms']:.0f}ms | "
                      f"次数: {stats['count']}")
        
        if self.task_status:
            print("\n📋 任务状态:")
            for task, status in self.task_status.items():
                emoji = "✅" if status == "completed" else "🔄" if status == "running" else "❌"
                print(f"  {emoji} {task}: {status}")
        
        print("=" * 50)
    
    def get_raw_data(self) -> Dict:
        """获取原始数据（用于导出）"""
        return {
            "duration_seconds": time.time() - self.start_time,
            "timing_stats": self.get_timing_stats(),
            "agent_calls": dict(self.agent_calls),
            "task_status": dict(self.task_status)
        }


class _TimingContext:
    """计时上下文管理器"""
    
    def __init__(self, collector: MetricsCollector, operation: str):
        self.collector = collector
        self.operation = operation
        self.start_time: float = 0
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration_ms = (time.time() - self.start_time) * 1000
        self.collector.record_timing(self.operation, duration_ms)


# 全局实例
_global_metrics: Optional[MetricsCollector] = None


def get_global_metrics() -> MetricsCollector:
    """获取全局指标收集器"""
    global _global_metrics
    if _global_metrics is None:
        _global_metrics = MetricsCollector()
    return _global_metrics


if __name__ == "__main__":
    # 测试指标收集
    metrics = MetricsCollector()
    
    # 模拟操作
    metrics.record_agent_call("Researcher")
    metrics.record_agent_call("Writer")
    metrics.record_agent_call("Researcher")
    
    with metrics.time_operation("research"):
        time.sleep(0.1)
    
    with metrics.time_operation("writing"):
        time.sleep(0.2)
    
    metrics.record_task_status("research_task", "completed")
    metrics.record_task_status("write_task", "completed")
    
    metrics.print_summary()
