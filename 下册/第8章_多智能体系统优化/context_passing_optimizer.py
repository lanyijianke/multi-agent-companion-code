#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第8章 多智能体系统优化 - 上下文传递优化实战

展示多智能体系统特有的优化问题：上下文膨胀。
随着智能体链路深度增加，如果每个智能体都将完整输出传递给下游，
prompt token 数量会线性增长。通过结构化提取，可以将 token 增长
从线性变为常数级。

【最佳实践】
1. 全量传递（Full Passthrough）：简单但 token 膨胀严重
2. 结构化传递（Structured Extraction）：增加一次轻量提取，大幅降低下游 token
3. Token 消耗估算与对比分析

运行方式：
python3 run_demo.py 下册/第8章_多智能体系统优化/context_passing_optimizer.py
"""

import asyncio
import time
import os
import sys

import tiktoken

# 导入项目专用的模型工具
try:
    from model_tools import call_model
    HAS_MODEL_TOOLS = True
except ImportError:
    HAS_MODEL_TOOLS = False


class AgentNode:
    """智能体节点 -- 调用大模型"""

    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role

    async def run(self, input_context: str, system_prompt: str = "") -> str:
        """调用真实 LLM 执行任务"""
        if not HAS_MODEL_TOOLS:
            raise RuntimeError("未检测到 model_tools，无法调用大模型。")

        start_time = time.time()
        print(f"  [智能体: {self.name}] 正在调用大模型...")
        try:
            prompt = f"{system_prompt}\n\n输入信息：\n{input_context}" if system_prompt else input_context
            content = await asyncio.to_thread(call_model, prompt)

            actual_latency = time.time() - start_time
            print(f"  [智能体: {self.name}] 响应成功 | 耗时: {actual_latency:.2f}s | 输出长度: {len(str(content))}字符")
            return str(content)
        except Exception as e:
            print(f"  [智能体: {self.name}] 调用失败: {e}")
            raise


class ContextPassingOptimizer:
    """上下文传递优化器

    对比两种智能体间上下文传递策略的 token 消耗差异：
    - 全量传递：智能体的完整输出直接传给下游
    - 结构化传递：提取关键字段后传递给下游
    """

    # 结构化提取提示词
    EXTRACTION_PROMPT = (
        "请从以下文本中提取关键信息，以 JSON 格式输出。"
        "只保留核心数据字段，去除冗余描述。\n\n"
        "原始文本：\n{text}"
    )

    def __init__(self):
        self.token_records = []

    def estimate_tokens(self, text: str) -> int:
        """使用 tiktoken (CL100K) 计算 token 数"""
        try:
            enc = tiktoken.get_encoding("cl100k_base")
            return max(1, len(enc.encode(text)))
        except Exception:
            # tiktoken 不可用时按经验值回退：中文约 0.5 token/字符
            return max(1, int(len(text) * 0.5))

    def _record(self, agent_name: str, prompt_tokens: int, is_extraction: bool = False):
        """记录一次智能体调用的 token 消耗"""
        self.token_records.append({
            "agent": agent_name,
            "prompt_tokens": prompt_tokens,
            "is_extraction": is_extraction
        })

    async def _extract_structured(self, text: str) -> str:
        """使用 LLM 从文本中提取结构化关键信息

        将上游智能体的完整输出送入提取提示词，让 LLM 提取核心字段。
        提取步骤虽然会多花一些 token，但这是单次开销；
        提取出的紧凑 JSON 会被所有下游智能体共享，省下的 token
        随链路深度成倍放大。
        """
        prompt = self.EXTRACTION_PROMPT.format(text=text)
        print(f"  [System] 结构化提取中... (输入 {len(text)} 字符)")
        result = await asyncio.to_thread(call_model, prompt)
        self._record("结构化提取", self.estimate_tokens(prompt), is_extraction=True)
        return str(result)

    async def run_full_passthrough(self, query: str) -> dict:
        """模式 A：全量传递

        每个智能体的完整输出直接成为下一个智能体的输入。
        token 消耗逐跳递增（线性膨胀）。
        """
        print(f"\n>>> [模式 A] 全量传递")
        self.token_records = []

        # 定义五个智能体
        info_agent = AgentNode("信息采集智能体", "information")
        analysis_agent = AgentNode("分析智能体", "analysis")
        validation_agent = AgentNode("数据校验智能体", "validation")
        review_agent = AgentNode("质量评估智能体", "review")
        response_agent = AgentNode("响应生成智能体", "response")

        # 第一跳：信息采集
        info_prompt = f"你是一个信息采集助手。请查询并详细描述以下请求相关的所有信息：\n{query}"
        self._record("信息采集智能体", self.estimate_tokens(info_prompt))
        info_result = await info_agent.run(query, system_prompt=info_prompt)

        # 第二跳：分析（接收完整上游输出）
        analysis_prompt = f"你是一个分析助手。请基于以下采集到的信息进行分析：\n{info_result}"
        self._record("分析智能体", self.estimate_tokens(analysis_prompt))
        analysis_result = await analysis_agent.run(info_result, system_prompt=analysis_prompt)

        # 第三跳：数据校验（接收前两跳的完整输出）
        validation_prompt = f"你是一个数据校验助手。请逐项校验以下信息的准确性，标注通过或异常：\n\n信息采集结果：\n{info_result}\n\n分析结果：\n{analysis_result}"
        self._record("数据校验智能体", self.estimate_tokens(validation_prompt))
        validation_result = await validation_agent.run(f"信息采集：{info_result}\n分析：{analysis_result}", system_prompt=validation_prompt)

        # 第四跳：质量评估（接收前三跳的完整输出）
        review_prompt = f"你是一个质量评估助手。请评估以下信息的完整性和质量：\n\n信息采集结果：\n{info_result}\n\n分析结果：\n{analysis_result}\n\n校验结果：\n{validation_result}"
        self._record("质量评估智能体", self.estimate_tokens(review_prompt))
        review_result = await review_agent.run(f"信息采集：{info_result}\n分析：{analysis_result}\n校验：{validation_result}", system_prompt=review_prompt)

        # 第五跳：响应生成（接收所有上游输出）
        response_prompt = f"你是一个客服助手。请基于以下信息生成用户回复：\n\n信息采集结果：\n{info_result}\n\n分析结果：\n{analysis_result}\n\n校验结果：{validation_result}\n\n评估结果：\n{review_result}"
        self._record("响应生成智能体", self.estimate_tokens(response_prompt))
        await response_agent.run(f"信息采集：{info_result}\n分析：{analysis_result}\n校验：{validation_result}\n评估：{review_result}", system_prompt=response_prompt)

        total_prompt_tokens = sum(r["prompt_tokens"] for r in self.token_records)
        return {
            "token_records": list(self.token_records),
            "total_prompt_tokens": total_prompt_tokens
        }

    async def run_structured_passing(self, query: str) -> dict:
        """模式 B：结构化传递

        每个智能体输出后，提取关键字段再传递给下游。
        token 消耗在各跳间基本持平。
        """
        print(f"\n>>> [模式 B] 结构化传递")
        self.token_records = []

        # 定义五个智能体
        info_agent = AgentNode("信息采集智能体", "information")
        analysis_agent = AgentNode("分析智能体", "analysis")
        validation_agent = AgentNode("数据校验智能体", "validation")
        review_agent = AgentNode("质量评估智能体", "review")
        response_agent = AgentNode("响应生成智能体", "response")

        # 第一跳：信息采集
        info_prompt = f"你是一个信息采集助手。请查询并详细描述以下请求相关的所有信息：\n{query}"
        self._record("信息采集智能体", self.estimate_tokens(info_prompt))
        info_result = await info_agent.run(query, system_prompt=info_prompt)

        # 提取关键字段
        info_extracted = await self._extract_structured(info_result)

        # 第二跳：分析（只接收提取结果）
        analysis_prompt = f"你是一个分析助手。请基于以下关键信息进行分析：\n{info_extracted}"
        self._record("分析智能体", self.estimate_tokens(analysis_prompt))
        analysis_result = await analysis_agent.run(info_extracted, system_prompt=analysis_prompt)

        # 提取分析结论
        analysis_extracted = await self._extract_structured(analysis_result)

        # 第三跳：数据校验（只接收提取结果）
        validation_prompt = f"你是一个数据校验助手。请基于以下信息逐项校验：\n关键信息：{info_extracted}\n分析结论：{analysis_extracted}"
        self._record("数据校验智能体", self.estimate_tokens(validation_prompt))
        validation_result = await validation_agent.run(f"关键信息：{info_extracted}\n分析结论：{analysis_extracted}", system_prompt=validation_prompt)

        # 提取校验结论
        validation_extracted = await self._extract_structured(validation_result)

        # 第四跳：质量评估（只接收提取结果）
        review_prompt = f"你是一个质量评估助手。请评估以下信息的完整性和质量：\n关键信息：{info_extracted}\n分析结论：{analysis_extracted}\n校验结论：{validation_extracted}"
        self._record("质量评估智能体", self.estimate_tokens(review_prompt))
        review_result = await review_agent.run(f"关键信息：{info_extracted}\n分析结论：{analysis_extracted}\n校验结论：{validation_extracted}", system_prompt=review_prompt)

        # 提取评估结论
        review_extracted = await self._extract_structured(review_result)

        # 第五跳：响应生成（只接收提取结果）
        response_prompt = f"你是一个客服助手。请基于以下信息生成用户回复：\n关键信息：{info_extracted}\n分析结论：{analysis_extracted}\n校验结论：{validation_extracted}\n评估结论：{review_extracted}"
        self._record("响应生成智能体", self.estimate_tokens(response_prompt))
        await response_agent.run(f"关键信息：{info_extracted}\n分析结论：{analysis_extracted}\n校验结论：{validation_extracted}\n评估结论：{review_extracted}", system_prompt=response_prompt)

        total_prompt_tokens = sum(r["prompt_tokens"] for r in self.token_records)
        return {
            "token_records": list(self.token_records),
            "total_prompt_tokens": total_prompt_tokens
        }

    def print_report(self, full_result: dict, structured_result: dict):
        """输出两种模式的 Token 消耗对比报告"""
        full_records = [r for r in full_result["token_records"] if not r["is_extraction"]]
        struct_records = [r for r in structured_result["token_records"] if not r["is_extraction"]]
        struct_extra = [r for r in structured_result["token_records"] if r["is_extraction"]]

        print(f"\n{'='*60}")
        print("上下文传递优化 - Token 消耗对比报告")
        print(f"{'='*60}")

        # 表头（加宽以适配 5 个智能体名称）
        header = f"{'智能体':20s} {'全量传递':>10s} {'结构化传递':>10s} {'节省比例':>10s}"
        print(header)
        print(f"{'-'*64}")

        for i in range(max(len(full_records), len(struct_records))):
            full_tokens = full_records[i]["prompt_tokens"] if i < len(full_records) else 0
            struct_tokens = struct_records[i]["prompt_tokens"] if i < len(struct_records) else 0
            name = full_records[i]["agent"] if i < len(full_records) else struct_records[i]["agent"]

            if full_tokens > 0:
                savings = (1 - struct_tokens / full_tokens) * 100
                savings_str = f"{savings:.1f}%"
            else:
                savings_str = "-"

            print(f"{name:16s} {full_tokens:10d} {struct_tokens:10d} {savings_str:>10s}")

            # 如果有对应的提取步骤，显示提取 token
            if i < len(struct_extra):
                ext_tokens = struct_extra[i]["prompt_tokens"]
                print(f"{'  → 提取步骤':16s} {'-':>10s} {ext_tokens:10d} {'(额外开销)':>10s}")

        print(f"{'-'*60}")

        full_total = full_result["total_prompt_tokens"]
        struct_total = structured_result["total_prompt_tokens"]
        total_savings = (1 - struct_total / full_total) * 100 if full_total > 0 else 0

        print(f"{'总 prompt tokens':16s} {full_total:10d} {struct_total:10d} {total_savings:>9.1f}%")
        print(f"{'='*60}")

        # 提取步骤的额外开销
        extraction_total = sum(r["prompt_tokens"] for r in struct_extra)
        print(f"\n💡 结构化传递额外开销（提取步骤）: {extraction_total} tokens")
        print(f"   但为下游节省了 {full_total - struct_total + extraction_total} tokens 的 prompt 开销")


async def main():
    print("多智能体上下文传递优化 - Token 消耗对比 (Real World Only)")

    # 环境检查
    if not HAS_MODEL_TOOLS or os.getenv("MODEL_CONFIG_FILE") is None:
        print("\n❌ 错误: 未检测到大模型配置。")
        print("请确保已配置 model_configs.json 并设置环境变量 MODEL_CONFIG_FILE。")
        sys.exit(1)

    query = "查询订单#9527的物流状态和库存剩余情况"
    optimizer = ContextPassingOptimizer()

    try:
        # 模式 A：全量传递
        full_result = await optimizer.run_full_passthrough(query)

        # 短暂间隔，避免 API 高频限制
        await asyncio.sleep(1)

        # 模式 B：结构化传递
        optimizer = ContextPassingOptimizer()  # 重置记录
        structured_result = await optimizer.run_structured_passing(query)

        # 输出对比报告
        optimizer.print_report(full_result, structured_result)

    except Exception as e:
        print(f"\n❌ 程序执行中断: {e}")


if __name__ == "__main__":
    asyncio.run(main())
