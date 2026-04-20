#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第8章 多智能体系统优化 - 基于智能体角色的模型分层匹配

展示多智能体系统中按角色匹配模型层次的优化手段。
不同角色对模型能力的需求差异巨大, 统一使用旗舰模型不仅浪费成本,
也不一定更快——轻量模型处理简单任务时推理速度往往更快。

本示例对比两种策略:
- 全员旗舰: 三个角色都用旗舰模型
- 角色分层: 网关用轻量模型, 分析用中档模型, 生成用旗舰模型

两种策略使用相同的查询和流水线结构, 唯一的区别是模型选择。
核心指标为延迟 (latency), 成本节省是模型分层的确定性附带收益。

运行方式:
python3 run_demo.py 下册/第8章_多智能体系统优化/model_layered_routing_gateway.py
"""

from enum import Enum
import time
import sys
import os

from model_tools import call_model


class AgentRole(Enum):
    """智能体角色枚举 -- 不同角色匹配不同的模型层次"""
    GATEWAY = "gateway"       # 网关角色: 意图识别、路由分发
    ANALYSIS = "analysis"     # 分析角色: 数据提取、逻辑推理
    GENERATION = "generation" # 生成角色: 内容创作、复杂合成


class RoleBasedModelRouter:
    """基于智能体角色的模型分层路由器

    核心思想: 不同角色对模型能力的需求差异巨大。
    网关角色只需要快速分类, 轻量模型就够; 生成角色需要深度推理,
    必须上旗舰模型。按角色匹配模型, 可以同时优化延迟和成本。
    """

    # 模型配置 -- 三个模型来自同一 provider, 接口兼容
    LAYER_CONFIGS = {
        "foundation": {
            "model": "gpt-5.4-mini",          # 轻量模型
            "max_tokens": 4096,
            "description": "轻量模型 - 适合意图识别",
        },
        "business": {
            "model": "gpt-5.2-codex",         # 中档模型
            "max_tokens": 4096,
            "description": "中档模型 - 适合逻辑推理",
        },
        "expert": {
            "model": "gpt-5.4",               # 旗舰模型
            "max_tokens": 4096,
            "description": "旗舰模型 - 适合高质量生成",
        },
    }

    # 角色到模型层的静态映射
    ROLE_LAYER_MAP = {
        AgentRole.GATEWAY: "foundation",
        AgentRole.ANALYSIS: "business",
        AgentRole.GENERATION: "expert",
    }

    def __init__(self, force_layer: str = None):
        """初始化路由器

        Args:
            force_layer: 如果指定, 所有角色都强制使用该层 (用于全员旗舰对比)
        """
        self.force_layer = force_layer
        self.role_stats = {
            role: {
                "total_latency": 0.0,
                "call_count": 0,
            }
            for role in AgentRole
        }

    def get_model_for_role(self, role: AgentRole) -> dict:
        """根据角色返回对应的模型配置"""
        layer = self.force_layer if self.force_layer else self.ROLE_LAYER_MAP[role]
        return self.LAYER_CONFIGS[layer]

    def process_with_role(self, role: AgentRole, prompt: str,
                          system_prompt: str = None) -> dict:
        """使用角色对应的模型处理请求, 并记录延迟"""
        config = self.get_model_for_role(role)
        start_time = time.time()

        try:
            response = call_model(
                prompt=prompt,
                system_prompt=system_prompt or f"你是一个{role.value}智能体。",
                model=config["model"],
                max_tokens=config["max_tokens"],
            )
        except Exception as e:
            return {"role": role.value, "error": str(e)}

        latency = time.time() - start_time

        # 记录延迟
        stats = self.role_stats[role]
        stats["total_latency"] += latency
        stats["call_count"] += 1

        return {
            "role": role.value,
            "model": config["model"],
            "response": str(response).strip(),
            "latency": latency,
        }

    def get_report(self) -> dict:
        """生成按角色归因的性能报告"""
        report = {}
        for role, stats in self.role_stats.items():
            if stats["call_count"] == 0:
                continue
            layer = self.force_layer if self.force_layer else self.ROLE_LAYER_MAP[role]
            config = self.LAYER_CONFIGS[layer]
            report[role.value] = {
                "layer": layer,
                "model": config["model"],
                "call_count": stats["call_count"],
                "total_latency": stats["total_latency"],
            }
        return report


def run_pipeline(router: RoleBasedModelRouter, query: str) -> dict:
    """运行三智能体流水线: 网关 -> 分析 -> 生成"""
    roles_sequence = [
        (AgentRole.GATEWAY,
         f"你是网关智能体。请解析用户意图并提取关键信息（30字以内）：\n{query}"),
        (AgentRole.ANALYSIS, None),
        (AgentRole.GENERATION, None),
    ]

    pipeline_result = None
    for i, (role, prompt) in enumerate(roles_sequence):
        if prompt is None:
            if role == AgentRole.ANALYSIS:
                prompt = (
                    "你是分析智能体。请基于以下关键信息完成结构化分析，"
                    "提炼订单状态、库存情况和回复要点（50字以内）：\n"
                    f"{pipeline_result}"
                )
            else:
                prompt = f"基于以下分析结果生成最终回复（50字以内）：\n{pipeline_result}"

        config = router.get_model_for_role(role)
        layer = router.force_layer or router.ROLE_LAYER_MAP[role]
        print(f"\n  [{i+1}] {role.value.upper()} 智能体"
              f" -> 层级: {layer} | 模型: {config['model']}")

        result = router.process_with_role(role, prompt)
        if "error" in result:
            print(f"    调用失败: {result['error']}")
            return {"error": result["error"]}

        print(f"    耗时: {result['latency']:.2f}s")
        pipeline_result = result["response"]

    return {"final_response": pipeline_result}


def print_comparison_report(report_all_expert: dict, report_role_based: dict):
    """输出两种策略的性能对比报告"""
    print(f"\n{'='*62}")
    print("  模型分层性能对比报告 (全员旗舰 gpt-5.4)")
    print(f"{'='*62}")

    print(f"{'角色':12s} {'分层模型':>18s} {'全员旗舰':>10s} {'角色分层':>10s} {'加速':>8s}")
    print(f"{'-'*62}")

    for role_name in report_all_expert:
        expert = report_all_expert[role_name]
        role_based = report_role_based.get(role_name, {})
        rb_latency = role_based.get("total_latency", 0)
        ex_latency = expert["total_latency"]

        if ex_latency > 0:
            speedup = (1 - rb_latency / ex_latency) * 100
            speedup_str = f"{speedup:.0f}%"
        else:
            speedup_str = "-"

        print(f"{role_name:12s} {role_based.get('model', '-'):>18s}"
              f" {ex_latency:>8.2f}s"
              f" {rb_latency:>8.2f}s"
              f" {speedup_str:>8s}")

    print(f"{'-'*62}")

    all_expert_total = sum(r["total_latency"] for r in report_all_expert.values())
    role_based_total = sum(r["total_latency"] for r in report_role_based.values())
    total_speedup = (
        (1 - role_based_total / all_expert_total) * 100
        if all_expert_total > 0 else 0
    )

    print(f"{'总计':12s} {'':>18s}"
          f" {all_expert_total:>8.2f}s"
          f" {role_based_total:>8.2f}s"
          f" {total_speedup:>7.1f}%")
    print(f"{'='*62}")


def main():
    print("基于智能体角色的模型分层匹配演示\n")

    if not os.getenv("MODEL_CONFIG_FILE"):
        print("  错误: 未检测到 MODEL_CONFIG_FILE 环境变量。")
        return

    query = "查询订单#9527的物流状态和库存剩余情况"

    # 模式 A: 全员旗舰 (所有角色都用旗舰模型)
    print(">>> [模式 A] 全员旗舰 (所有角色使用旗舰模型)")
    router_all_expert = RoleBasedModelRouter(force_layer="expert")
    result_a = run_pipeline(router_all_expert, query)
    if "error" in result_a:
        print(f"\n  程序中断: {result_a['error']}")
        return

    time.sleep(1)  # 避免 API 高频限制

    # 模式 B: 角色分层 (网关=轻量, 分析=中档, 生成=旗舰)
    print("\n>>> [模式 B] 角色分层 (网关=轻量, 分析=中档, 生成=旗舰)")
    router_role_based = RoleBasedModelRouter()
    result_b = run_pipeline(router_role_based, query)
    if "error" in result_b:
        print(f"\n  程序中断: {result_b['error']}")
        return

    # 输出对比报告
    print_comparison_report(
        router_all_expert.get_report(),
        router_role_based.get_report(),
    )


if __name__ == "__main__":
    main()
