#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
协调器-工作者模式完整实现

本示例展示了生产级协调器-工作者设计模式的核心实现。
包含：
1. 结构化数据模型
2. 工作者选择与派发
3. 状态追踪与监控
4. 错误处理与重试
5. Map-Reduce 风格的调度执行
6. 质量检查与重规划（监控与反馈闭环）
7. MCP 工具调用 - 工作者可调用外部工具获取真实数据
"""

import os
import sys
import json
import asyncio
import uuid
from enum import Enum
from datetime import datetime
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from model_tools.model_client import create_client
from model_tools.mcp_client import MCPClientWrapper


class TaskStatus(Enum):
    """任务状态枚举"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    NEEDS_REPLAN = "needs_replan"


class SubTask(BaseModel):
    """子任务数据模型"""
    id: str = Field(description="唯一标识符")
    worker_type: str = Field(description="目标工作者类型")
    content: str = Field(description="任务描述")
    depends_on: List[str] = Field(default_factory=list)
    status: TaskStatus = Field(default=TaskStatus.PENDING)
    result: Optional[str] = None
    error: Optional[str] = None
    retries: int = 0
    assigned_worker: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    # 重规划相关字段
    replan_count: int = 0
    original_content: Optional[str] = None
    quality_score: Optional[float] = None
    quality_feedback: Optional[str] = None

    model_config = {"arbitrary_types_allowed": True}


class OrchestrationResult(BaseModel):
    """协调执行的完整结果"""
    request: str = Field(description="原始用户请求")
    sub_tasks: List[SubTask] = Field(default_factory=list)
    final_output: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    success: bool = False
    replan_history: List[Dict[str, Any]] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def duration_seconds(self) -> Optional[float]:
        """计算总执行时长"""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    def summary(self) -> str:
        """生成执行摘要"""
        completed = sum(1 for t in self.sub_tasks if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in self.sub_tasks if t.status in (TaskStatus.FAILED, TaskStatus.NEEDS_REPLAN))
        duration = f" | 耗时: {self.duration_seconds:.2f}秒" if self.duration_seconds else ""
        replan_info = f" | 反馈动作: {len(self.replan_history)} 次" if self.replan_history else ""
        return f"任务执行{'成功' if self.success else '失败'} | 子任务: {completed} 完成, {failed} 失败{replan_info}{duration}"


class Worker:
    """专业工作者智能体"""

    def __init__(self, name: str, specialty: str, capability: str, use_tools: bool = False):
        self.name = name
        self.specialty = specialty
        self.capability = capability
        self.use_tools = use_tools
        self.client = create_client()
        self.tool_manager = MCPClientWrapper() if use_tools else None

    async def execute(self, task: str) -> str:
        """执行分配的子任务，基于 ReAct 推理行动循环支持多轮工具调用

        注意：当前模型调用与工具调用仍是同步接口。这里虽然使用 async
        作为统一调度接口，但执行过程中依然会阻塞事件循环。
        """
        print(f"  [工作者 {self.name}] 正在处理: {task[:50]}...")

        system_prompt = f"你是一个专业的{self.specialty}。你的专长是：{self.capability}。请根据你的专业知识，高质量地完成以下任务。"

        if not self.use_tools or not self.tool_manager:
            # 无工具场景：直接调用模型
            result = self.client.call_model(prompt=task, system_prompt=system_prompt)
            print(f"  [工作者 {self.name}] 执行完成: {result[:60]}...")
            return f"[{self.name}]: {result}"

        # ========== ReAct 循环 ==========
        tools = self.tool_manager.get_tool_schemas()
        system_with_tools = (
            system_prompt
            + "\n如需获取实时数据，请调用相应工具。调用天气工具时必须指定具体城市名。"
            + "\n你可以根据工具返回的结果决定是否需要继续调用其他工具。"
            + "\n当所有必要信息都已获取后，直接给出最终答案，无需再调用工具。"
        )

        conversation = []
        max_rounds = 5  # 收敛护栏：防止无限循环

        for round_idx in range(max_rounds):
            response = self.client.call_model(
                prompt=task if round_idx == 0 else "",
                system_prompt=system_with_tools,
                tools=tools,
                tool_choice="auto",
                conversation_history=conversation if conversation else None
            )

            if isinstance(response, dict) and "tool_calls" in response:
                # 模型请求调用工具 -> 执行工具并将结果加入对话历史
                conversation.append({
                    "role": "assistant",
                    "content": response.get("content") or "",
                    "tool_calls": response["tool_calls"]
                })

                for tool_call in response["tool_calls"]:
                    func_name = tool_call["function"]["name"]
                    func_args = json.loads(tool_call["function"]["arguments"])
                    tool_call_id = tool_call["id"]
                    print(f"  [工作者 {self.name}] 第{round_idx + 1}轮 调用工具: {func_name}({func_args})")
                    tool_result = self.tool_manager.execute_tool(func_name, func_args)
                    print(f"  [工作者 {self.name}] 工具返回: {tool_result[:80]}...")

                    conversation.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": tool_result
                    })
                # 继续循环，让模型基于工具结果决定下一步
                print(f"  [工作者 {self.name}] 已获取工具结果，进入下一轮推理...")
            else:
                # 模型不再请求调用工具 -> 得到最终答案
                result = response if isinstance(response, str) else response.get("content", "")
                print(f"  [工作者 {self.name}] ReAct 循环结束（{round_idx + 1}轮），执行完成: {result[:60]}...")
                return f"[{self.name}]: {result}"

        # 达到最大轮次，强制要求模型给出最终答案
        result = self.client.call_model(
            prompt="请基于以上对话中获取的所有信息，直接给出最终答案。",
            system_prompt=system_prompt,
            conversation_history=conversation
        )
        result = result if isinstance(result, str) else result.get("content", "")
        print(f"  [工作者 {self.name}] 达到最大轮次 {max_rounds}，强制结束: {result[:60]}...")
        return f"[{self.name}]: {result}"


class Orchestrator:
    """协调器智能体"""

    def __init__(self, max_retries: int = 2, max_replans: int = 1):
        self.client = create_client()
        self.max_retries = max_retries
        # 整个运行过程中允许触发的调整/替代动作总数上限
        self.max_replans = max_replans

        self.workers: Dict[str, Worker] = {
            "collector": Worker(
                name="WeatherCollector",
                specialty="天气数据采集专员",
                capability="调用天气工具查询多个城市的实时天气信息，整理气象数据",
                use_tools=True
            ),
            "analyst": Worker(
                name="AnalysisExpert",
                specialty="数据分析师",
                capability="对比分析多城市气象数据，找出温度、湿度、天气类型的规律与差异"
            ),
            "writer": Worker(
                name="ReportWriter",
                specialty="报告撰写员",
                capability="根据分析结论，撰写结构清晰、语言简洁的天气对比分析报告"
            )
        }

    async def plan(self, user_request: str) -> List[SubTask]:
        """任务分解"""
        print("[协调器] 正在分析请求并制定执行计划...")

        worker_descriptions = "\n".join([
            f"- {wtype}: {w.capability}"
            for wtype, w in self.workers.items()
        ])

        prompt = f"""请将以下用户请求分解为 2 到 4 个具体的子任务。

用户请求："{user_request}"

可用的工作者及其能力：
{worker_descriptions}

要求：
1. 每个子任务应该明确、具体、可独立执行
2. 合理分配给最适合的工作者类型
3. collector 负责调用工具获取原始天气数据，analyst 负责分析，writer 负责撰写报告

请仅返回一个 JSON 数组，格式如下：
[
    {{"worker_type": "collector", "content": "具体任务描述"}},
    {{"worker_type": "analyst", "content": "具体任务描述"}}
]
"""
        response = self.client.call_model(
            prompt=prompt,
            system_prompt="你是一个善于任务分解和项目规划的协调专家。"
        )

        try:
            cleaned = response.strip()
            if cleaned.startswith('```json'):
                cleaned = cleaned[7:-3].strip()
            elif cleaned.startswith('```'):
                cleaned = cleaned[3:-3].strip()

            task_list = json.loads(cleaned)

            sub_tasks = [
                SubTask(
                    id=str(uuid.uuid4())[:8],
                    worker_type=t.get("worker_type", "collector"),
                    content=t.get("content", ""),
                    depends_on=t.get("depends_on", []) or []
                )
                for t in task_list
            ]
            self._apply_default_dependencies(sub_tasks)

            print(f"[协调器] 已分解为 {len(sub_tasks)} 个子任务")
            return sub_tasks

        except Exception as e:
            print(f"[协调器] 计划解析失败: {e}")
            return []

    def select_worker(self, sub_task: SubTask) -> Optional[Worker]:
        """根据子任务指定的 worker_type 选择对应工作者"""
        worker = self.workers.get(sub_task.worker_type)
        if worker:
            sub_task.assigned_worker = worker.name
            print(f"  [路由] 任务 {sub_task.id} -> {worker.name}")
        return worker

    def _apply_default_dependencies(
        self,
        tasks: List[SubTask],
        all_tasks: Optional[List[SubTask]] = None
    ) -> None:
        """为未显式声明依赖的任务补上章节案例的默认依赖关系"""
        task_pool = all_tasks or tasks
        collector_ids = [t.id for t in task_pool if t.worker_type == "collector"]
        analyst_ids = [t.id for t in task_pool if t.worker_type == "analyst"]

        for task in tasks:
            if task.depends_on:
                continue

            if task.worker_type == "collector":
                task.depends_on = []
            elif task.worker_type == "analyst":
                task.depends_on = collector_ids.copy()
            elif task.worker_type == "writer":
                task.depends_on = analyst_ids.copy() or collector_ids.copy()
            else:
                task.depends_on = []

    def _build_execution_prompt(self, sub_task: SubTask, all_tasks: List[SubTask]) -> str:
        """为存在依赖的任务拼接上游结果上下文"""
        if not sub_task.depends_on:
            return sub_task.content

        task_lookup = {task.id: task for task in all_tasks}
        dependency_blocks = []
        for dep_id in sub_task.depends_on:
            dependency = task_lookup.get(dep_id)
            if not dependency or not dependency.result:
                continue

            source = dependency.assigned_worker or dependency.worker_type
            dependency_blocks.append(
                f"### {source} 的结果\n"
                f"原任务：{dependency.content}\n"
                f"执行结果：\n{dependency.result}"
            )

        if not dependency_blocks:
            return sub_task.content

        return (
            f"{sub_task.content}\n\n"
            "已完成的上游任务结果如下，请严格基于这些结果完成当前任务，不要假设未提供的数据：\n\n"
            + "\n\n".join(dependency_blocks)
        )

    def _dependencies_completed(self, sub_task: SubTask, all_tasks: List[SubTask]) -> bool:
        """判断一个任务的依赖是否全部完成"""
        if not sub_task.depends_on:
            return True

        task_lookup = {task.id: task for task in all_tasks}
        return all(
            task_lookup.get(dep_id) is not None
            and task_lookup[dep_id].status == TaskStatus.COMPLETED
            for dep_id in sub_task.depends_on
        )

    def _schedule_ready_tasks(
        self,
        all_tasks: List[SubTask],
        task_map: Dict[asyncio.Task, SubTask],
    ) -> None:
        """仅调度依赖已满足且尚未运行的任务"""
        running_ids = {task.id for task in task_map.values()}

        for sub_task in all_tasks:
            if sub_task.id in running_ids or sub_task.status != TaskStatus.PENDING:
                continue
            if not self._dependencies_completed(sub_task, all_tasks):
                continue

            asyncio_task = asyncio.create_task(self.execute_with_retry(sub_task, all_tasks))
            task_map[asyncio_task] = sub_task

    def _mark_blocked_tasks(self, all_tasks: List[SubTask]) -> None:
        """将依赖无法满足的悬空任务标记为失败，避免静默停留在 PENDING"""
        task_lookup = {task.id: task for task in all_tasks}

        for sub_task in all_tasks:
            if sub_task.status != TaskStatus.PENDING or not sub_task.depends_on:
                continue

            unresolved = [
                dep_id
                for dep_id in sub_task.depends_on
                if dep_id not in task_lookup
                or task_lookup[dep_id].status != TaskStatus.COMPLETED
            ]
            if not unresolved:
                continue

            sub_task.status = TaskStatus.FAILED
            sub_task.error = f"依赖任务未完成: {', '.join(unresolved)}"
            sub_task.completed_at = datetime.now()

    def _extract_worker_output(self, worker_result: Optional[str]) -> Optional[str]:
        """去掉工作者名称前缀，保留最终正文"""
        if not worker_result:
            return worker_result

        if worker_result.startswith("[") and "]:" in worker_result:
            return worker_result.split("]:", 1)[1].strip()
        return worker_result

    def _get_writer_output(self, completed_tasks: List[SubTask]) -> Optional[str]:
        """优先返回 writer 任务的输出，保持章节案例的流水线语义"""
        writer_tasks = [
            task for task in completed_tasks
            if task.worker_type == "writer" and task.result
        ]
        if not writer_tasks:
            return None

        return self._extract_worker_output(writer_tasks[-1].result)

    async def execute_subtask(
        self,
        sub_task: SubTask,
        all_tasks: Optional[List[SubTask]] = None
    ) -> SubTask:
        """执行单个子任务"""
        all_tasks = all_tasks or [sub_task]
        sub_task.status = TaskStatus.IN_PROGRESS
        sub_task.started_at = datetime.now()

        worker = self.select_worker(sub_task)
        if not worker:
            sub_task.status = TaskStatus.FAILED
            sub_task.error = f"未找到工作者类型: {sub_task.worker_type}"
            sub_task.completed_at = datetime.now()
            return sub_task

        try:
            execution_prompt = self._build_execution_prompt(sub_task, all_tasks)
            result = await worker.execute(execution_prompt)
            sub_task.result = result
            sub_task.status = TaskStatus.COMPLETED
        except Exception as e:
            sub_task.error = str(e)
            sub_task.status = TaskStatus.FAILED

        sub_task.completed_at = datetime.now()
        return sub_task

    async def execute_with_retry(
        self,
        sub_task: SubTask,
        all_tasks: Optional[List[SubTask]] = None
    ) -> SubTask:
        """带重试机制的任务执行"""
        all_tasks = all_tasks or [sub_task]
        while sub_task.retries <= self.max_retries:
            await self.execute_subtask(sub_task, all_tasks)

            if sub_task.status == TaskStatus.COMPLETED:
                return sub_task

            sub_task.retries += 1
            if sub_task.retries <= self.max_retries:
                sub_task.status = TaskStatus.PENDING
                print(f"  [重试] 任务 {sub_task.id} 第 {sub_task.retries} 次重试...")
                await asyncio.sleep(0.5 * sub_task.retries)

        # 重试耗尽，标记为需要重新规划
        sub_task.status = TaskStatus.NEEDS_REPLAN
        sub_task.completed_at = datetime.now()
        return sub_task

    # ==================== 监控与反馈 ====================

    def quality_check(self, sub_task: SubTask) -> tuple:
        """
        轻量级质量检查：协调器自行评估子任务结果是否可接受。

        返回: (is_acceptable, feedback, score)
        - is_acceptable: 结果是否可以直接用于聚合
        - feedback: 如果不可接受，说明原因和改进建议
        - score: 0-1 质量评分

        注意：这不是独立验证（那是第3章 PEV 模式中验证者智能体的职责），
        而是协调器的快速自查，关注"结果是否可用"而非"结果是否完美"。
        """
        if not sub_task.result:
            return False, "无结果", 0.0

        prompt = f"""请快速评估以下子任务的执行结果是否基本完成了任务要求。

原始任务：{sub_task.content}
执行结果：{sub_task.result[:500]}

判断标准：不需要完美，但要可用（即结果与任务相关、内容不是空泛的套话）。
返回 JSON 格式：{{"acceptable": true/false, "score": 0.0到1.0, "feedback": "简要说明"}}"""

        response = self.client.call_model(
            prompt=prompt,
            system_prompt="你是质量检查员，请给出简洁的评估结果。只返回JSON。"
        )

        try:
            result = json.loads(response.strip())
            return (
                result.get("acceptable", True),
                result.get("feedback", ""),
                float(result.get("score", 0.5))
            )
        except (json.JSONDecodeError, ValueError):
            # 解析失败时默认接受，避免因格式问题阻塞流程
            return True, "质量检查解析失败，默认接受", 0.5

    async def replan_failed_tasks(
        self,
        failed_tasks: List[SubTask],
        completed_tasks: List[SubTask],
        user_request: str
    ) -> List[SubTask]:
        """
        针对失败的子任务生成替代方案。

        策略：将失败任务的上下文（错误信息、已完成任务的结果）反馈给大模型，
        让它生成更合理的替代任务。与第3章的完整回溯不同，这里只替换失败部分，
        已成功的结果保持不变。
        """
        completed_context = "\n".join([
            f"- [{t.worker_type}] {t.content}: 已完成"
            for t in completed_tasks
        ]) or "无"

        failed_context = "\n".join([
            f"- [{t.worker_type}] {t.content}: 失败 (错误: {t.error})"
            for t in failed_tasks
        ])

        prompt = f"""以下是执行失败的子任务，请为每个失败任务生成一个替代方案。

原始用户请求：{user_request}

已完成的子任务（可作为参考）：
{completed_context}

失败的子任务：
{failed_context}

请为每个失败任务生成一个替代方案，考虑：
1. 可能缩小任务范围
2. 可能更换执行方式
3. 尽量利用已完成任务的结果

返回 JSON 数组：[{{"original_id": "原任务ID", "worker_type": "类型", "content": "新任务描述"}}]
如果某个任务确实无法替代，可以省略。"""

        response = self.client.call_model(
            prompt=prompt,
            system_prompt="你是任务规划专家，善于根据失败原因调整执行方案。"
        )

        try:
            cleaned = response.strip()
            if cleaned.startswith('```json'):
                cleaned = cleaned[7:-3].strip()
            elif cleaned.startswith('```'):
                cleaned = cleaned[3:-3].strip()

            task_list = json.loads(cleaned)
            new_tasks = []
            for t in task_list:
                original_id = t.get("original_id", "")
                new_task = SubTask(
                    id=str(uuid.uuid4())[:8],
                    worker_type=t.get("worker_type", "collector"),
                    content=t.get("content", ""),
                    depends_on=t.get("depends_on", []) or [],
                )
                new_task.original_content = f"替代 {original_id} 的重规划任务"
                new_tasks.append(new_task)

            self._apply_default_dependencies(
                new_tasks, completed_tasks + failed_tasks + new_tasks
            )
            print(f"  [重规划] 为 {len(failed_tasks)} 个失败任务生成了 {len(new_tasks)} 个替代方案")
            return new_tasks

        except Exception as e:
            print(f"  [重规划] 替代方案解析失败: {e}")
            return []

    async def adjust_task(self, sub_task: SubTask) -> SubTask:
        """
        根据质量反馈调整子任务并重新执行。

        与完整重规划不同，这里只修改任务描述，保留原有工作者分配，
        是一个轻量级调整——类似于项目经理发现交付质量不达标时，
        不换人也不推翻计划，只是把需求说得更清楚一点。
        """
        prompt = f"""以下子任务的执行结果质量不佳，请根据反馈调整任务描述。

原始任务：{sub_task.content}
执行结果：{sub_task.result[:300]}
质量反馈：{sub_task.quality_feedback}

请生成一个更明确、更具体的任务描述，引导工作者产出更好的结果。
只返回新的任务描述文本，不要其他内容。"""

        adjusted_content = self.client.call_model(
            prompt=prompt,
            system_prompt="你是任务优化专家，善于通过改进任务描述来提升执行质量。"
        )

        sub_task.original_content = sub_task.original_content or sub_task.content
        sub_task.content = adjusted_content.strip()
        sub_task.replan_count += 1
        sub_task.status = TaskStatus.PENDING
        sub_task.result = None
        sub_task.error = None

        print(f"  [调整] 任务 {sub_task.id} 内容已修改: {sub_task.content[:50]}...")
        return sub_task

    def _partition_tasks(self, tasks: List[SubTask]) -> tuple:
        """将任务列表分为已完成和需要处理（失败/需重规划）两组"""
        completed = [t for t in tasks if t.status == TaskStatus.COMPLETED]
        needs_attention = [
            t for t in tasks
            if t.status in (TaskStatus.FAILED, TaskStatus.NEEDS_REPLAN)
        ]
        return completed, needs_attention

    async def _handle_completed_task(
        self,
        sub_task: SubTask,
        all_sub_tasks: List[SubTask],
        user_request: str,
        total_replan_actions: int,
    ) -> Optional[SubTask]:
        """
        动态处理单个已完成的子任务。

        这是动态协调模式的核心分流点：
        - 已完成任务（COMPLETED）: 先做质量检查，再决定是否调整
        - 失败或需重规划任务（FAILED / NEEDS_REPLAN）: 直接尝试生成替代任务

        参数:
            sub_task: 刚完成的子任务
            all_sub_tasks: 所有子任务的列表（包括新生成的替代任务）
            user_request: 原始用户请求（重规划时需要）
            total_replan_actions: 当前已执行的调整/替代动作总数

        返回:
            None -- 任务已接受，无需进一步操作
            SubTask -- 需要重新执行的任务（调用者负责创建 asyncio.Task）
        """
        if sub_task.status == TaskStatus.COMPLETED:
            # 立即质量检查
            print(f"  [质量检查] 任务 {sub_task.id}: 检查中...")
            ok, feedback, score = self.quality_check(sub_task)
            sub_task.quality_score = score
            sub_task.quality_feedback = feedback

            if not ok:
                print(f"  [质量检查] 任务 {sub_task.id}: 评分 {score} -- 不通过 ({feedback[:30]})")
                if sub_task.replan_count < self.max_retries and total_replan_actions < self.max_replans:
                    adjusted = await self.adjust_task(sub_task)
                    return adjusted
                else:
                    print(f"  [质量检查] 任务 {sub_task.id}: 已达调整上限，接受当前结果")
                return None
            else:
                print(f"  [质量检查] 任务 {sub_task.id}: 评分 {score} -- 通过")
                return None

        elif sub_task.status in (TaskStatus.FAILED, TaskStatus.NEEDS_REPLAN):
            # FAILED / NEEDS_REPLAN 任务立即尝试生成替代方案
            if total_replan_actions < self.max_replans:
                completed = [t for t in all_sub_tasks if t.status == TaskStatus.COMPLETED]
                new_tasks = await self.replan_failed_tasks(
                    [sub_task], completed, user_request
                )
                if new_tasks:
                    all_sub_tasks.extend(new_tasks)
                    return new_tasks[0]
            else:
                print(f"  [动态监控] 任务 {sub_task.id}: 已达重规划上限")
            return None

        return None

    async def run(self, user_request: str) -> OrchestrationResult:
        """执行完整的协调流程：Plan → Map（动态监控）→ [Replan] → Reduce

        与批量模式的区别：协调器在每个子任务完成时立即根据其终态做处理。
        已完成任务进入质量检查分支；失败/需重规划任务进入替代方案分支。
        这样可以更早发现问题并采取行动，而不是等所有任务结束后再统一处理。

        注意：当前 Worker 内部仍包含同步阻塞调用，因此这套实现更准确地说
        是“动态监控控制流”示例，而不是已经实现真实非阻塞并行 IO 的执行器。
        """
        result = OrchestrationResult(request=user_request)
        result.started_at = datetime.now()

        print("\n" + "=" * 60)
        print(f"[协调器] 收到请求: {user_request[:60]}...")
        print("=" * 60)

        # 1. Plan（保持不变：一次性全部分解）
        sub_tasks = await self.plan(user_request)
        if not sub_tasks:
            result.final_output = "无法生成执行计划"
            result.completed_at = datetime.now()
            return result

        result.sub_tasks = sub_tasks

        # 2. Map + Monitor（动态监控模式）
        # 使用 asyncio.wait(FIRST_COMPLETED) 实现流式监控：
        # 每当一个子任务完成，协调器立即根据终态做质量检查或重规划，
        # 而不是等所有任务都完成后才统一处理。
        print("\n[协调器] 开始动态执行子任务（实时监控模式）...")

        task_map: Dict[asyncio.Task, SubTask] = {}
        self._schedule_ready_tasks(sub_tasks, task_map)

        total_replan_actions = 0
        while task_map:
            # 等待任意一个任务完成
            done, _ = await asyncio.wait(
                task_map.keys(), return_when=asyncio.FIRST_COMPLETED
            )

            for asyncio_task in done:
                sub_task = task_map.pop(asyncio_task)

                print(f"\n  [动态监控] 任务 {sub_task.id} 完成，状态: {sub_task.status.value}")

                # 立即处理：根据终态进入质量检查或重规划分支
                task_to_redo = await self._handle_completed_task(
                    sub_task, sub_tasks, user_request, total_replan_actions
                )

                if task_to_redo is not None:
                    # 记录操作历史
                    is_adjustment = (task_to_redo.id == sub_task.id)
                    history_entry = {
                        "round": total_replan_actions + 1,
                        "trigger": "quality_check_failed" if is_adjustment else "task_failed",
                        "task_id": sub_task.id,
                        "action": "adjust" if is_adjustment else "replace",
                        "new_task_id": task_to_redo.id,
                    }
                    result.replan_history.append(history_entry)
                    total_replan_actions += 1

                    print(f"  [动态监控] 已重新排入任务 {task_to_redo.id}")

            self._schedule_ready_tasks(sub_tasks, task_map)

        self._mark_blocked_tasks(sub_tasks)

        # 3. Reduce（聚合结果）
        completed, needs_attention = self._partition_tasks(sub_tasks)
        print(f"\n[协调器] 执行完成: {len(completed)} 成功, {len(needs_attention)} 失败")
        if result.replan_history:
            print(f"[协调器] 共触发 {len(result.replan_history)} 次反馈动作")

        if needs_attention:
            for t in needs_attention:
                print(f"  警告 任务 {t.id} 失败: {t.error}")

        if completed:
            writer_output = self._get_writer_output(completed)
            if writer_output:
                print("\n[协调器] 检测到 writer 结果，直接作为最终输出...")
                result.final_output = writer_output
            else:
                print("\n[协调器] 正在聚合处理结果...")

                results_text = "\n\n".join([
                    f"### {t.assigned_worker} 的结果:\n{t.result}"
                    for t in completed if t.result
                ])

                aggregation_prompt = f"""请将以下各工作者的结果整合为一份完整、连贯的最终报告。

原始用户请求：{user_request}

各工作者输出：
{results_text}

要求：
1. 综合各方数据，形成统一的结论
2. 保持逻辑连贯，结构清晰
3. 突出关键信息和核心要点
"""
                result.final_output = self.client.call_model(
                    prompt=aggregation_prompt,
                    system_prompt="你是一个能够整合多方数据、输出高质量报告的协调专家。"
                )

            result.success = True
        else:
            result.final_output = "所有子任务执行失败，无法生成最终结果"

        result.completed_at = datetime.now()

        print("\n" + "=" * 60)
        print("[最终输出]:")
        print("=" * 60)
        print(result.final_output)
        print("=" * 60)
        print(f"\n{result.summary()}")

        return result


async def main():
    """演示协调器-工作者模式的完整执行流程"""
    orchestrator = Orchestrator(max_retries=2, max_replans=1)

    user_query = "查询北京、上海、深圳三个城市的天气，并生成一份天气对比分析报告。"

    result = await orchestrator.run(user_query)

    print("\n[调试信息] 子任务详情:")
    for task in result.sub_tasks:
        duration = ""
        if task.started_at and task.completed_at:
            duration = f" ({(task.completed_at - task.started_at).total_seconds():.1f}s)"
        print(f"  - [{task.status.value}] {task.id}: {task.content[:40]}...{duration}")


if __name__ == "__main__":
    asyncio.run(main())
