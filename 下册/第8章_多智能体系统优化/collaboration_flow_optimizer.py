#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第8章 多智能体系统优化 - 协作流程优化实战

展示如何通过并行编排显著降低多智能体系统的链路延迟。

【核心对比】
- 串行模式：5 个智能体 依次执行，总耗时 = 各环节之和
- 并行模式：互不依赖的专家智能体并发执行，总耗时 = 串行阶段 + max(并行阶段) + 串行阶段

两种模式使用完全相同的 5 个智能体，唯一的区别是执行顺序。
这样读者可以清楚地看到：提速完全来自并行编排，而非偷换了工作量。

【最佳实践】
1. 识别独立任务：分析 智能体间的数据依赖，找出可以并行的环节
2. asyncio.gather 并行调度：将独立任务并发执行
3. asyncio.to_thread 非阻塞调用：将同步 HTTP 请求卸载到线程池

运行方式：
python3 run_demo.py 下册/第8章_多智能体系统优化/collaboration_flow_optimizer.py
"""

import asyncio
import time
import os
import sys

# 导入项目专用的模型工具
try:
    from model_tools import call_model
    HAS_MODEL_TOOLS = True
except ImportError:
    HAS_MODEL_TOOLS = False


class SpecialistAgent:
    """领域专家智能体

    每个专家负责一个独立的信息维度，拥有专属的提示词和外部 IO 延迟。
    在真实系统中，io_delay 对应的是数据库查询、第三方 API 调用等
    网络往返时间。本示例用 asyncio.sleep 模拟这类异步 IO 等待。
    """

    def __init__(self, name: str, task_prompt: str, io_delay: float = 0):
        self.name = name
        self.task_prompt = task_prompt
        self.io_delay = io_delay  # 模拟外部 IO 延迟（秒）

    async def run(self, input_data: str) -> str:
        """执行任务：IO 等待 + LLM 推理"""
        if not HAS_MODEL_TOOLS:
            raise RuntimeError("未检测到 model_tools，无法调用大模型。")

        # 模拟外部 IO 等待（数据库查询、第三方 API 调用等）
        # asyncio.sleep 是非阻塞的，不会占用事件循环线程
        if self.io_delay > 0:
            await asyncio.sleep(self.io_delay)

        start_time = time.time()
        print(f"  [智能体: {self.name}] 正在处理... (IO 等待 {self.io_delay}s)")

        prompt = f"{self.task_prompt}\n\n输入信息：\n{input_data}"
        # 同步 HTTP 请求会阻塞事件循环线程，导致所有协程排队等待。
        # asyncio.to_thread 将同步调用卸载到线程池，保持事件循环的响应性。
        content = await asyncio.to_thread(call_model, prompt)

        actual_latency = time.time() - start_time
        print(f"  [智能体: {self.name}] 响应成功 | 耗时: {actual_latency:.2f}s")
        return str(content)


def _build_agents():
    """构建 5 个职责各异的领域专家智能体

    三个查询类智能体 的 io_delay 不同，模拟不同外部服务的响应速度差异：
    - 订单查询：0.5s（内部数据库，较快）
    - 物流追踪：0.8s（第三方 API，较慢）
    - 库存核对：0.3s（缓存查询，最快）
    """
    return {
        "intent": SpecialistAgent(
            "意图解析",
            "你是一个意图解析助手。请从用户请求中提取订单号和查询类型，"
            "以 JSON 格式输出（50 字以内）。",
        ),
        "order": SpecialistAgent(
            "订单查询",
            "你是一个订单查询助手。根据以下解析结果，"
            "生成该订单的状态信息（50 字以内）。",
            io_delay=0.5,
        ),
        "logistics": SpecialistAgent(
            "物流追踪",
            "你是一个物流追踪助手。根据以下解析结果，"
            "生成该订单的物流信息（50 字以内）。",
            io_delay=0.8,
        ),
        "inventory": SpecialistAgent(
            "库存核对",
            "你是一个库存核对助手。根据以下解析结果，"
            "生成相关商品的库存状况（50 字以内）。",
            io_delay=0.3,
        ),
        "summary": SpecialistAgent(
            "响应生成",
            "你是一个客服助手。请将以下各维度的查询结果整合为一条完整的用户回复"
            "（100 字以内）。",
        ),
    }


# ============================================================
# 模式 A：串行流水线（优化前）
# ============================================================

async def run_sequential_workflow(query: str):
    """串行流水线：5 个智能体 依次执行，互不依赖的专家也只能排队等待。"""
    print(f"\n>>> [模式 A] 串行流水线")

    agents = _build_agents()

    start_time = time.time()

    # 全部串行：每个智能体 等上一个完成后才开始
    intent_result = await agents["intent"].run(query)
    order_result = await agents["order"].run(intent_result)
    logistics_result = await agents["logistics"].run(intent_result)
    inventory_result = await agents["inventory"].run(intent_result)
    final = await agents["summary"].run(
        f"订单: {order_result}\n物流: {logistics_result}\n库存: {inventory_result}"
    )

    duration = time.time() - start_time
    print(f"  串行模式总耗时: {duration:.2f}s")
    return duration


# ============================================================
# 模式 B：并行编排（优化后）
# ============================================================

async def run_optimized_workflow(query: str):
    """并行编排：互不依赖的专家智能体并发执行，总耗时大幅缩短。"""
    print(f"\n>>> [模式 B] 并行编排")

    agents = _build_agents()

    start_time = time.time()

    # 第一阶段：意图解析（所有专家都依赖它，必须先完成）
    intent_result = await agents["intent"].run(query)

    # 第二阶段：三个专家并行执行
    # 这三个智能体都只需要 intent_result，互不依赖，可以同时发起。
    # IO 等待（数据库、API 调用）和 LLM 推理都会在并行中被重叠，
    # 总耗时 = max(订单, 物流, 库存) 而非 sum(订单, 物流, 库存)。
    print(f"  [System] 启动并行调度: 订单查询 + 物流追踪 + 库存核对...")
    # 【避坑指南】
    # 1. asyncio.gather 默认 return_exceptions=False，任何一个任务异常会导致全部取消
    #    如需容错，使用: await asyncio.gather(..., return_exceptions=True)
    # 2. 并行请求可能触发 API 提供商的 QPS 限制（如每秒 10 次），
    #    实际生产中应使用 asyncio.Semaphore 控制并发度
    # 3. asyncio.to_thread 底层使用线程池（默认大小 min(32, cpu_count+4)），
    #    大量并发时线程池本身可能成为瓶颈
    order_result, logistics_result, inventory_result = await asyncio.gather(
        agents["order"].run(intent_result),
        agents["logistics"].run(intent_result),
        agents["inventory"].run(intent_result),
    )

    # 第三阶段：汇总生成（依赖所有专家的结果）
    final = await agents["summary"].run(
        f"订单: {order_result}\n物流: {logistics_result}\n库存: {inventory_result}"
    )

    duration = time.time() - start_time
    print(f"  并行模式总耗时: {duration:.2f}s")
    return duration


async def main():
    print("多智能体协作效率优化 - 串行 vs 并行性能对比 (Real World Only)")

    # 环境检查
    if not HAS_MODEL_TOOLS or os.getenv("MODEL_CONFIG_FILE") is None:
        print("\n  错误: 未检测到大模型配置。")
        print("请确保已配置 model_configs.json 并设置环境变量 MODEL_CONFIG_FILE。")
        sys.exit(1)

    query = "查询订单#9527的物流状态和库存剩余情况"

    try:
        t1 = await run_sequential_workflow(query)
        await asyncio.sleep(1)
        t2 = await run_optimized_workflow(query)

        print("\n" + "=" * 50)
        print("  性能对比报告")
        print(f"  串行模式耗时: {t1:.2f}s")
        print(f"  并行模式耗时: {t2:.2f}s")
        print(f"  响应提速: {t1/t2:.2f}x")
        print(f"  延迟压缩: {(1 - t2/t1)*100:.1f}%")
        print("=" * 50)
    except Exception as e:
        print(f"\n  程序执行中断: {e}")


if __name__ == "__main__":
    asyncio.run(main())
