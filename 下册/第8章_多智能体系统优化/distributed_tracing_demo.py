#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第8章 多智能体系统优化 - 基于 Arize Phoenix 的多智能体链路追踪实战

【教学定位】
本示例展示如何使用 Arize Phoenix 对多智能体协作进行全链路观测。
Phoenix 基于 OpenInference 语义规范，天然支持 AGENT、TOOL、CHAIN 等 LLM 专用 span 类型，
比通用分布式追踪框架更能贴合智能体系统的诊断需求。

【核心技术】
1. Phoenix OTel 接入：两行代码完成初始化（register + get_tracer）
2. @tracer.tool 装饰器：将外部工具调用自动标记为 TOOL span
3. openinference_span_kind="agent"：创建 AGENT 类型的 span
4. span.set_input / span.set_output：记录智能体的输入与输出
5. LLM 调用：通过 model_tools 接入大模型，在 span 中记录模型名和响应

【运行方式】
1. 先启动 Phoenix 服务器（另开终端）：
   python -m phoenix.server.main serve
2. 然后运行本示例：
   python3 run_demo.py 下册/第8章_多智能体系统优化/distributed_tracing_demo.py
3. 浏览器访问 http://localhost:6006 查看追踪链路
"""

import time
import json
import sys
import os

# 导入项目专用的模型工具
try:
    from model_tools import call_model, env_manager
    HAS_MODEL_TOOLS = True
except ImportError:
    HAS_MODEL_TOOLS = False

# Phoenix 追踪初始化
from phoenix.otel import register

# 生产环境建议使用 register(batch=True)，批量发送 span 数据，
# 减少 gRPC 网络往返次数，适合高吞吐场景。
# 本示例使用默认的同步模式，方便教学演示——每个 span 产生后立即发送，
# 你可以在 Phoenix UI 中实时看到 span 出现。
tracer_provider = register(project_name="multi-agent-demo")
tracer = tracer_provider.get_tracer(__name__)

# ⚠️ 如果 Phoenix 服务器（http://localhost:6006）未启动，
# span 数据会静默丢失——不会报错，也不会在终端看到任何提示。
# 这是因为 OTel SDK 的设计哲学是"观测系统不应影响业务系统"，
# 导出失败时只会在内部计数器中记录，不会抛出异常。
# 排查追踪不到问题时，第一步永远是确认 Phoenix 是否在运行。

# 添加项目根目录到路径
current_file = os.path.abspath(__file__)
companion_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if companion_root not in sys.path:
    sys.path.insert(0, companion_root)


# ---- 工具函数（自动成为 TOOL span） ----

# 为什么 @tracer.tool 装饰的函数在 智能体的 span 内调用时，
# TOOL span 会自动嵌套到 AGENT span 下面？
#
# 答案是 OTel 的 Context Propagation 机制。
# Python 的 OTel SDK 使用 contextvars 维护一个"当前 span"上下文，
# tracer.start_as_current_span() 会将新建的 span 设为当前上下文，
# 内部所有在同一个上下文中创建的 span 都会自动成为它的子 span。
# 当 @tracer.tool 装饰的函数被调用时，它内部同样通过 start_as_current_span
# 创建 span，OTel 会读取当前上下文中的 parent span，从而建立父子关系。
# 这个机制不需要你手动传递 span 引用，就像线程局部变量一样自动工作。

@tracer.tool(name="order_query", description="查询订单数据库")
def query_order(order_id: str) -> dict:
    """模拟订单查询——典型的外部 IO 瓶颈点"""
    time.sleep(2.1)
    return {"order_id": order_id, "status": "shipped", "amount": 299.0}


@tracer.tool(name="inventory_check", description="检查库存状态")
def check_inventory(product_id: str) -> dict:
    """模拟库存查询"""
    time.sleep(0.8)
    return {"product_id": product_id, "stock": 150}


@tracer.tool(name="logistics_lookup", description="查询物流信息")
def lookup_logistics(order_id: str) -> dict:
    """模拟物流查询——另一个潜在瓶颈点"""
    time.sleep(1.5)
    return {"order_id": order_id, "carrier": "SF-Express", "status": "运输中"}


# ---- 智能体基类 ----

class TracedAgent:
    """支持链路追踪的智能体基类"""

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description

    def process(self, input_data: str) -> str:
        # openinference_span_kind="agent" 将这个 span 标记为 AGENT 类型。
        # OpenInference 语义规范定义了四种核心 span 类型：
        #   - AGENT: 代表一个智能体的完整执行过程（包含思考、工具调用、LLM 调用等）
        #   - CHAIN: 代表一组连续的处理步骤，像一个流水线
        #   - TOOL:  代表一次外部工具/API 调用（数据库、搜索引擎等）
        #   - LLM:   代表一次大模型的推理调用
        # Phoenix UI 会根据这些类型使用不同的图标和颜色来区分展示，
        # 在 span 树中一眼就能看出哪些是智能体、哪些是工具调用、哪些是 LLM 调用。
        with tracer.start_as_current_span(
            f"{self.name}.Task",
            openinference_span_kind="agent",
            attributes={"agent.name": self.name},
        ) as span:
            span.set_input(input_data)
            result = self._execute(input_data)
            span.set_output(result)
            return result

    def _call_llm(self, prompt: str) -> str:
        """调用真实 LLM 模型，并创建 LLM span 展示 Phoenix 的追踪能力。"""

        if not HAS_MODEL_TOOLS:
            raise ImportError(
                "distributed_tracing_demo 依赖 model_tools，请确认已安装并配置好环境。"
                "参考 companion_code/README.md 进行安装。"
            )

        config = env_manager.get_model_config()
        model_name = config.get("model", "unknown")

        response = call_model(prompt, max_tokens=100)

        # 手动创建 LLM span（保持教学可控性，而非依赖 auto_instrument）
        with tracer.start_as_current_span("llm_call") as span:
            span.set_attribute("openinference.span.kind", "LLM")
            span.set_attribute("llm.model_name", model_name)
            span.set_attribute(
                "llm.invocation_parameters",
                json.dumps({"temperature": 0.0, "max_tokens": 100}),
            )
            span.set_input(value=prompt)
            span.set_output(value=response)
            # token 用量近似估算
            span.set_attribute("llm.token_count.prompt", len(prompt) // 4)
            span.set_attribute("llm.token_count.completion", len(response) // 4)
            return response

    def _execute(self, input_data: str) -> str:
        raise NotImplementedError


# ---- 业务智能体 ----

class ReceptionAgent(TracedAgent):
    """接待智能体：解析用户意图并分配任务"""

    def _execute(self, input_data: str) -> str:
        # 使用 _call_llm 模拟 LLM 调用——Phoenix UI 中可以看到
        # AGENT span 下嵌套的 LLM span，以及 token 用量等属性
        llm_result = self._call_llm(f"请解析用户意图: {input_data}")
        return f"{llm_result} -> 需要查询订单、库存和物流"


class AnalysisAgent(TracedAgent):
    """分析智能体：调用外部工具收集信息"""

    def _execute(self, input_data: str) -> str:
        # 工具调用会自动嵌套为 TOOL 子 span
        order_info = query_order("ORD-20250330")
        inventory_info = check_inventory("PRD-001")
        logistics_info = lookup_logistics("ORD-20250330")
        return (
            f"订单状态: {order_info['status']}, "
            f"库存: {inventory_info['stock']}件, "
            f"物流: {logistics_info['carrier']} - {logistics_info['status']}"
        )


class ExecutionAgent(TracedAgent):
    """执行智能体：汇总信息并生成最终响应"""

    def _execute(self, input_data: str) -> str:
        time.sleep(0.6)
        return f"处理完成 -> {input_data}"


# ---- 主入口 ----

@tracer.chain(name="run_demo")
def run_demo():
    """编排三个智能体的协作链路，CHAIN span 作为根节点将所有 span 串联到同一条 trace。"""
    reception = ReceptionAgent("接待智能体")
    analysis = AnalysisAgent("分析智能体")
    execution = ExecutionAgent("执行智能体")

    # Phoenix 自动将所有 span 关联到同一条追踪链路下
    print("开始模拟多智能体协作流程...\n")
    res1 = reception.process("用户想查询订单 ORD-20250330 的物流状态")
    print(f"  接待 -> {res1}")

    res2 = analysis.process(res1)
    print(f"  分析 -> {res2}")

    res3 = execution.process(res2)
    print(f"  执行 -> {res3}")

    return res3


def main():
    print("\n--- [Phoenix 多智能体链路追踪] ---\n")
    print("请确保已启动 Phoenix 服务器:")
    print("  python -m phoenix.server.main serve")
    print("追踪数据将发送至 http://localhost:6006\n")

    run_demo()

    print("\n--- [追踪完成] ---")
    print("请在 Phoenix UI (http://localhost:6006) 中查看完整的 span 树与耗时分布")


if __name__ == "__main__":
    main()
