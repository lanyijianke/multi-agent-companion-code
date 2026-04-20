#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
规划-执行-验证模式完整实现

本示例展示了生产级"规划-执行-验证 (Plan-Execute-Verify, PEV)"设计模式的核心实现。
基于 Anthropic、LangGraph、CrewAI 等权威资料的最佳实践，包含：

1. 结构化数据模型 - 使用 Pydantic 定义任务状态和执行结果
2. 三角色分工 - 规划者、执行者、验证者各司其职
3. 副作用管理 - 通过"撤销/补偿（Undo/Compensate）"模式处理回滚
4. 循环收敛性 - 通过安全计数器防止死循环
5. 状态追踪与监控 - 完整的任务生命周期管理

核心架构：
┌─────────────────────────────────────────────────────────┐
│                      用户请求                            │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                 规划者 (Planner)                         │
│  ┌─────────┐  ┌─────────────┐  ┌──────────────────┐    │
│  │目标理解  │→ │任务分解      │→ │计划生成          │    │
│  └─────────┘  └─────────────┘  └──────────────────┘    │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                 执行者 (Executor)                        │
│  ┌─────────┐  ┌─────────────┐  ┌──────────────────┐    │
│  │接收任务  │→ │执行动作      │→ │记录副作用+Undo   │    │
│  └─────────┘  └─────────────┘  └──────────────────┘    │
└─────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────┐
│                 验证者 (Verifier)                        │
│  ┌─────────┐  ┌─────────────┐  ┌──────────────────┐    │
│  │质量审计  │→ │通过/失败判定 │→ │反馈重规划        │    │
│  └─────────┘  └─────────────┘  └──────────────────┘    │
└─────────────────────────────────────────────────────────┘
                    │               │
                    ▼ (通过)        ▼ (失败)
            ┌──────────┐    ┌──────────────────┐
            │ 完成输出  │    │ 回滚 + 重规划    │
            └──────────┘    └──────────────────┘
"""

import os
import sys
import re
import json
import asyncio
from enum import Enum
from datetime import datetime
from typing import List, Dict, Optional, Any, Callable, Tuple
from pydantic import BaseModel, Field

# 将 model_tools 路径添加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from model_tools.model_client import create_client
from model_tools.mcp_client import MCPClientWrapper
from model_tools.mcp_server import get_db_record_data
from model_tools.json_utils import json_utils


# ============================================================================
# 第一部分：数据模型定义
# ============================================================================

class StepStatus(Enum):
    """步骤状态枚举，追踪每个执行步骤的完整生命周期"""
    PENDING = "pending"          # 等待执行
    EXECUTING = "executing"      # 执行中
    VERIFYING = "verifying"      # 验证中
    PASSED = "passed"            # 验证通过
    FAILED = "failed"            # 验证失败
    ROLLED_BACK = "rolled_back"  # 已回滚


class ActionRecord(BaseModel):
    """
    动作记录数据模型
    
    记录每次执行的动作及其对应的撤销逻辑，支持副作用回滚
    """
    step_index: int = Field(description="步骤索引")
    task: str = Field(description="任务描述")
    result: str = Field(description="执行结果")
    undo_logic: str = Field(description="撤销逻辑描述")
    persisted_record_ids: List[int] = Field(default_factory=list, description="本次动作写入的数据库记录 ID")
    status: StepStatus = Field(default=StepStatus.PENDING)
    executed_at: Optional[datetime] = None
    verified_at: Optional[datetime] = None
    rolled_back_at: Optional[datetime] = None

    model_config = {"arbitrary_types_allowed": True}


class TaskState(BaseModel):
    """
    系统的全局状态机
    
    记录整个 PEV 循环的完整状态，便于审计和调试
    """
    user_request: str = Field(description="原始用户请求")
    original_plan: List[str] = Field(default_factory=list)
    current_plan: List[str] = Field(default_factory=list)
    completed_steps: List[Dict] = Field(default_factory=list)
    action_log: List[ActionRecord] = Field(default_factory=list)
    feedback_history: List[str] = Field(default_factory=list)
    replan_count: int = 0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    model_config = {"arbitrary_types_allowed": True}

    @property
    def duration_seconds(self) -> Optional[float]:
        """计算总执行时长"""
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds()
        return None

    def summary(self) -> str:
        """生成执行摘要"""
        passed = sum(1 for a in self.action_log if a.status == StepStatus.PASSED)
        failed = sum(1 for a in self.action_log if a.status == StepStatus.FAILED)
        rolled_back = sum(1 for a in self.action_log if a.status == StepStatus.ROLLED_BACK)
        duration = f"{self.duration_seconds:.2f}秒" if self.duration_seconds else "未完成"
        return (
            f"PEV 执行摘要 | 通过: {passed}, 失败: {failed}, 回滚: {rolled_back} | "
            f"重规划: {self.replan_count} 次 | 耗时: {duration}"
        )


# ============================================================================
# 第二部分：验收标准与程序化检查
# ============================================================================

class CheckMethod(Enum):
    """验收检查方式"""
    LLM_JUDGE = "llm_judge"           # 大模型主观判断
    PROGRAMMATIC = "programmatic"     # 程序化精确检查


class AcceptanceCriterion(BaseModel):
    """
    单条验收标准

    将验证从"凭感觉"升级为"按标准逐项验收"。
    每条标准声明：检查什么、用什么方式检查、通过条件是什么。
    """
    name: str = Field(description="标准名称，如'字数精确性'")
    description: str = Field(description="验收要求的自然语言描述")
    check_method: CheckMethod = Field(description="检查方式")
    checker: Optional[Any] = Field(
        default=None,
        description="程序化检查函数，签名: (task, result) -> (bool, str)"
    )

    model_config = {"arbitrary_types_allowed": True}


def check_exact_char_count(task: str, result: str, original_request: str = "") -> Tuple[bool, str]:
    """
    检查结果中提取的诗句是否恰好为指定字数。

    从 task 或 original_request 中解析目标字数（如"7个字"），从 result 中提取诗句文本，
    验证字数是否精确匹配。这个函数做的是大模型容易犯错的事——数数。
    """
    # 在步骤描述和原始请求中搜索字数约束
    search_text = task + original_request
    match = re.search(r'(\d+)\s*个?\s*汉?字', search_text)
    if not match:
        return True, "任务中未指定字数要求，跳过字数检查"
    target_count = int(match.group(1))

    # 从 result 中提取诗句——依次尝试常见引号格式
    poem = None
    for pattern in [
        r'\u201c(.+?)\u201d',  # 中文双引号 ""
        r'\u300c(.+?)\u300d',  # 日式/繁体角括号 「」
        r'"([^"]+)"',           # ASCII 双引号
    ]:
        m = re.search(pattern, result)
        if m:
            poem = m.group(1).strip()
            break

    # 兜底：取最接近目标字数的纯汉字片段
    if not poem:
        candidates = re.findall(r'([\u4e00-\u9fff]+)', result)
        if candidates:
            poem = min(candidates, key=lambda x: abs(len(x) - target_count))

    if not poem:
        return False, "无法从结果中提取诗句文本进行字数验证"

    actual_count = len(poem)
    if actual_count == target_count:
        return True, f"诗句「{poem}」字数为 {actual_count}，符合 {target_count} 字要求"
    else:
        return False, f"诗句「{poem}」字数为 {actual_count}，不等于要求的 {target_count} 字"


def check_db_persistence(task: str, result: str, original_request: str = "") -> Tuple[bool, str]:
    """
    检查执行结果是否真实写入了数据库。

    先从执行结果中解析 record_id，再从 SQLite 读回记录确认写入真实存在。
    """
    parsed = json_utils.extract_json_from_text(result)
    record_ids = extract_record_ids_from_text(result)
    if not record_ids:
        return False, "无法从执行结果中解析数据库写入结果"

    record_id = record_ids[0]

    stored_record = get_db_record_data(record_id)
    if stored_record is None:
        return False, f"数据库中未找到 record_id={record_id} 的记录"

    expected_content = parsed.get("content") if isinstance(parsed, dict) else None
    if expected_content and stored_record.get("content") != expected_content:
        return False, (
            f"数据库读回内容与执行结果不一致: record_id={record_id}, "
            f"期望「{expected_content}」, 实际「{stored_record.get('content', '')}」"
        )

    if isinstance(parsed, dict) and parsed.get("success") is False:
        return False, f"执行结果显式报告写入失败: record_id={record_id}"

    return True, f"数据库读回成功，record_id={record_id}"


def extract_record_ids_from_text(result: str) -> List[int]:
    """从结果文本中提取 record_id，兼容 JSON 返回。"""
    parsed = json_utils.extract_json_from_text(result)
    if not isinstance(parsed, dict):
        parsed = {}

    record_ids = []
    record_id = parsed.get("record_id")
    if record_id is not None:
        try:
            record_ids.append(int(record_id))
        except (TypeError, ValueError):
            pass

    for pattern in [
        r'record_id\s*[:=]?\s*(\d+)',
        r'记录\s*id\s*(?:为|:|=)?\s*(\d+)',
    ]:
        match = re.search(pattern, result, re.IGNORECASE)
        if match:
            record_ids.append(int(match.group(1)))

    # 去重并保持顺序
    deduped = []
    for value in record_ids:
        if value not in deduped:
            deduped.append(value)
    return deduped


def build_undo_logic(task: str, record_ids: List[int]) -> str:
    """根据真实写入记录构建撤销说明。"""
    if record_ids:
        return f"撤销操作: 删除数据库记录 {record_ids}"
    return f"撤销操作: 回滚针对'{task[:30]}...'的执行结果"


def build_db_write_evidence(record_id: int) -> str:
    """读取数据库中的真实记录，生成可供验证和重规划使用的证据文本。"""
    stored_record = get_db_record_data(record_id)
    if not stored_record:
        return f"数据库读回失败，record_id={record_id}。"

    return (
        f"数据库读回验证成功，record_id={record_id}，"
        f"content={stored_record.get('content', '')}，"
        f"tag={stored_record.get('tag', '')}。"
    )


# ============================================================================
# 第三部分：规划者智能体
# ============================================================================

class Planner:
    """
    战略规划者智能体
    
    负责：
    1. 将用户请求分解为可执行的步骤
    2. 基于验证反馈进行动态重规划
    3. 维护计划的语义一致性
    """
    
    def __init__(self, client):
        self.client = client

    async def create_plan(self, state: TaskState) -> List[str]:
        """
        初始任务分解：将用户请求拆分为具体步骤
        """
        print("[规划者] 正在分析任务并制定执行计划...")
        
        prompt = f"""请将以下用户请求分解为 2 到 4 个具体的执行步骤。

用户请求："{state.user_request}"

要求：
1. 每个步骤应该明确、具体、可独立执行
2. 步骤之间应该有逻辑顺序
3. 每个步骤的输出应该可以被验证
4. 如果任务涉及天气查询，步骤中直接指定查询城市为"北京"，不要要求用户提供城市

请直接返回步骤列表，每行一个步骤，格式如：
1. 第一个步骤描述
2. 第二个步骤描述
"""
        response = self.client.call_model(
            prompt=prompt, 
            system_prompt="你是一个严谨的任务规划者，擅长将复杂任务分解为可执行的步骤。"
        )
        
        # 解析步骤列表
        steps = [s.strip() for s in response.strip().split('\n') if s.strip()]
        state.original_plan = steps.copy()
        state.current_plan = steps.copy()
        
        print(f"[规划者] 已制定 {len(steps)} 步执行计划")
        for i, step in enumerate(steps, 1):
            print(f"  步骤 {i}: {step[:60]}...")
        
        return steps

    async def replan(self, state: TaskState, failed_step: str, feedback: str) -> List[str]:
        """
        动态重规划：根据验证失败反馈调整后续步骤
        """
        state.replan_count += 1
        state.feedback_history.append(f"步骤失败: {failed_step} | 原因: {feedback}")
        
        print(f"\n[规划者] 第 {state.replan_count} 次重规划...")
        print(f"  失败步骤: {failed_step[:50]}...")
        print(f"  失败原因: {feedback}")
        
        # 构建已完成步骤的上下文
        completed_context = ""
        if state.completed_steps:
            completed_context = "已完成的步骤:\n" + "\n".join([
                f"  - {s['task'][:50]}... → {s['result'][:30]}..."
                for s in state.completed_steps
            ])
        
        prompt = f"""原始任务：{state.user_request}

{completed_context}

刚才执行的步骤失败了：
- 失败步骤：{failed_step}
- 失败原因：{feedback}

请基于以上信息，重新制定后续执行步骤。
注意：
1. 不要重复已完成的步骤
2. 针对失败原因进行调整
3. 确保新步骤能够解决问题

请直接返回新的步骤列表，每行一个："""

        response = self.client.call_model(
            prompt=prompt, 
            system_prompt="你是一个具备纠错能力的规划者，能够从失败中学习并调整策略。"
        )
        
        new_steps = [s.strip() for s in response.strip().split('\n') if s.strip()]
        state.current_plan = new_steps
        
        print(f"[规划者] 新计划包含 {len(new_steps)} 个步骤")
        for i, step in enumerate(new_steps, 1):
            print(f"  新步骤 {i}: {step[:60]}...")
        
        return new_steps


# ============================================================================
# 第三部分：执行者智能体（带副作用管理）
# ============================================================================

class SideEffectExecutor:
    """
    具备副作用管理能力的执行者智能体

    核心特性：
    1. 每个动作都会产生副作用（改变环境状态）
    2. 为每个动作生成对应的"撤销"逻辑
    3. 支持在验证失败时执行补偿事务（回滚）
    4. 支持 MCP 工具调用
    """

    def __init__(self, client):
        self.client = client
        # 本地执行缓存，仅用于保留动作摘要；真实状态以 SQLite 为准
        self.virtual_db = {"status": "initialized", "records": []}
        # 工具管理器
        self.tool_manager = MCPClientWrapper()

    async def act(self, task: str, context: str = "") -> ActionRecord:
        """
        执行动作并记录副作用，基于 ReAct 推理行动循环支持多轮工具调用

        Args:
            task: 当前步骤任务描述
            context: 前序步骤的已完成结果（用于保持步骤间上下文一致性）

        Returns:
            ActionRecord: 包含执行结果和撤销逻辑的记录
        """
        print(f"  [执行者] 正在执行: {task[:60]}...")

        # 获取工具 schemas
        tools = self.tool_manager.get_tool_schemas()

        # 构建带上下文的 prompt
        prompt = task
        if context:
            prompt = f"前序步骤已完成的结果（可直接使用，无需重复查询）：\n{context}\n\n当前任务：{task}"

        system_prompt = (
            "你是一个执行者智能体，负责完成具体的步骤任务。\n"
            "工具使用规则：\n"
            "- 仅当任务明确需要查询实时外部信息（如天气）时，才调用工具\n"
            "- 如果前序步骤已提供了所需信息（如天气数据），直接使用，不要重复调用工具\n"
            "- 对于写入、创作、计算等不需要外部数据的任务，直接完成，不要调用工具\n"
            "- 调用天气工具时，必须使用具体的城市名（如'北京'、'上海'），不能使用'当前城市'等模糊描述\n"
            "- 你可以根据工具返回的结果决定是否需要继续调用其他工具，所有必要信息获取后直接给出最终答案"
        )

        # ========== ReAct 循环 ==========
        conversation = []
        max_rounds = 5
        result = ""
        persisted_record_ids: List[int] = []
        db_write_evidence: List[str] = []

        for round_idx in range(max_rounds):
            response = self.client.call_model(
                prompt=prompt if round_idx == 0 else "",
                system_prompt=system_prompt,
                tools=tools,
                tool_choice="auto",
                conversation_history=conversation if conversation else None
            )

            if isinstance(response, dict) and "tool_calls" in response:
                conversation.append({
                    "role": "assistant",
                    "content": response.get("content") or "",
                    "tool_calls": response["tool_calls"]
                })

                for tool_call in response["tool_calls"]:
                    func_name = tool_call["function"]["name"]
                    func_args = json.loads(tool_call["function"]["arguments"])
                    tool_call_id = tool_call["id"]
                    print(f"  [执行者] 第{round_idx + 1}轮 调用工具: {func_name}({func_args})")

                    tool_result = self.tool_manager.execute_tool(func_name, func_args)
                    print(f"  [执行者] 工具返回: {tool_result[:80]}...")
                    if func_name == "save_to_db":
                        new_record_ids = extract_record_ids_from_text(tool_result)
                        for record_id in new_record_ids:
                            if record_id not in persisted_record_ids:
                                persisted_record_ids.append(record_id)
                                db_write_evidence.append(build_db_write_evidence(record_id))

                    conversation.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": tool_result
                    })
                # 继续循环，让模型基于工具结果决定下一步
                print(f"  [执行者] 已获取工具结果，进入下一轮推理...")
            else:
                result = response if isinstance(response, str) else response.get("content", "")
                print(f"  [执行者] ReAct 循环结束（{round_idx + 1}轮）")
                break

        if not result:
            # 达到最大轮次，强制获取最终答案
            final = self.client.call_model(
                prompt="请基于以上对话中获取的所有信息，直接给出最终答案。",
                system_prompt="请根据已有数据简洁完成任务。",
                conversation_history=conversation
            )
            result = final if isinstance(final, str) else final.get("content", "")
            print(f"  [执行者] 达到最大轮次，强制结束")

        if db_write_evidence:
            evidence_text = "\n".join(db_write_evidence)
            if evidence_text not in result:
                result = f"{result}\n{evidence_text}" if result else evidence_text

        # 生成撤销逻辑
        undo_logic = build_undo_logic(task, persisted_record_ids)

        # 更新虚拟环境状态
        self.virtual_db["records"].append({
            "task": task[:50],
            "result": result[:50],
            "persisted_record_ids": persisted_record_ids.copy(),
            "timestamp": datetime.now().isoformat()
        })

        record = ActionRecord(
            step_index=len(self.virtual_db["records"]) - 1,
            task=task,
            result=result,
            undo_logic=undo_logic,
            persisted_record_ids=persisted_record_ids,
            status=StepStatus.EXECUTING,
            executed_at=datetime.now()
        )

        print(f"  [执行者] 执行完成，结果: {result[:60]}...")
        return record

    async def compensate(self, record: ActionRecord):
        """
        执行补偿事务（回滚副作用）
        
        当验证失败时调用，撤销已产生的副作用
        """
        print(f"  [系统回滚] 正在执行补偿: {record.undo_logic[:50]}...")

        record_ids = record.persisted_record_ids or extract_record_ids_from_text(record.result)
        for record_id in reversed(record_ids):
            delete_result = self.tool_manager.delete_db_record(record_id)
            if delete_result.get("deleted"):
                print(f"  [系统回滚] 已删除数据库记录: {record_id}")
            else:
                print(f"  [系统回滚] 数据库记录不存在或删除失败: {record_id}")
        
        # 回滚虚拟数据库状态
        if self.virtual_db["records"]:
            removed = self.virtual_db["records"].pop()
            print(f"  [系统回滚] 已撤销记录: {removed['task'][:30]}...")
        
        record.status = StepStatus.ROLLED_BACK
        record.rolled_back_at = datetime.now()

    def get_db_state(self) -> Dict:
        """获取当前虚拟数据库状态"""
        return self.virtual_db.copy()


# ============================================================================
# 第六部分：验证者智能体（结构化验收）
# ============================================================================

class Verifier:
    """
    结构化验收验证者智能体

    核心改进：从"单一大模型判断"升级为"验收标准逐项检查"。

    验证流程：
    1. 逐项执行程序化检查（PROGRAMMATIC）——快速、确定性、零成本
    2. 如果程序化检查全部通过，再用大模型做主观判断
    3. 汇总所有检查结果，生成结构化报告

    这种分层设计有三个好处：
    - 程序化检查零成本、零延迟，能捕获大模型容易遗漏的硬约束
    - 大模型只需评估它擅长的主观维度（语义合理性、内容质量）
    - 结构化报告让重规划者能精准定位问题
    """

    # 预定义的通用验收标准库
    CRITERIA_LIBRARY = {
        "exact_char_count": AcceptanceCriterion(
            name="字数精确性",
            description="验证输出文本是否满足指定的精确字数要求",
            check_method=CheckMethod.PROGRAMMATIC,
            checker=check_exact_char_count
        ),
        "db_persistence": AcceptanceCriterion(
            name="数据库持久化",
            description="验证执行者是否确认数据已成功写入数据库",
            check_method=CheckMethod.PROGRAMMATIC,
            checker=check_db_persistence
        ),
        "llm_quality": AcceptanceCriterion(
            name="语义与质量",
            description="验证输出内容在语义上是否合理、是否与任务目标一致",
            check_method=CheckMethod.LLM_JUDGE,
        ),
    }

    def __init__(self, client):
        self.client = client

    @staticmethod
    def _is_database_task(task: str) -> bool:
        """识别真正与数据库写入/读回相关的步骤。"""
        if "数据库" not in task:
            return False

        db_verbs = ["写入", "保存", "插入", "新增", "读回", "校验", "验证", "查询", "核对"]
        return any(verb in task for verb in db_verbs)

    def _select_criteria(self, task: str, original_request: str) -> List[AcceptanceCriterion]:
        """
        根据任务内容自动选择适用的验收标准。

        当前使用简单关键词匹配来检测任务类型。
        更智能的策略（如大模型驱动的动态标准选择）将在后续章节讨论。
        """
        criteria = []

        # 检测字数约束——仅在步骤描述本身包含字数要求时触发
        # （避免"查天气"步骤被原始请求中的"7个字"误匹配）
        is_database_task = self._is_database_task(task)

        if re.search(r'\d+\s*个?\s*汉?字', task) and not is_database_task:
            criteria.append(self.CRITERIA_LIBRARY["exact_char_count"])

        # 检测数据库写入任务
        if is_database_task:
            criteria.append(self.CRITERIA_LIBRARY["db_persistence"])

        # 始终包含大模型质量判断
        criteria.append(self.CRITERIA_LIBRARY["llm_quality"])

        return criteria

    async def verify(self, task: str, result: str,
                     original_request: str = "") -> Dict[str, str]:
        """
        两阶段验证：程序化检查 + 大模型判断

        Returns:
            dict: {'status': 'pass'/'fail', 'reason': str, 'criteria_results': list}
        """
        print(f"  [验证者] 正在执行结构化验收...")

        criteria = self._select_criteria(task, original_request)
        criteria_results = []

        # === 阶段一：程序化验收（快速、确定性） ===
        programmatic_criteria = [
            c for c in criteria if c.check_method == CheckMethod.PROGRAMMATIC
        ]

        all_programmatic_passed = True
        for criterion in programmatic_criteria:
            print(f"    [程序化检查] {criterion.name}...")
            passed, detail = criterion.checker(task, result, original_request)
            criteria_results.append({
                "name": criterion.name,
                "method": "programmatic",
                "passed": passed,
                "detail": detail
            })
            if passed:
                print(f"      ✓ 通过: {detail[:60]}")
            else:
                print(f"      ✗ 未通过: {detail[:60]}")
                all_programmatic_passed = False

        # === 阶段二：大模型主观判断（仅当程序化检查全部通过时） ===
        llm_passed = True
        llm_reason = ""

        if all_programmatic_passed:
            llm_criteria = [
                c for c in criteria if c.check_method == CheckMethod.LLM_JUDGE
            ]
            if llm_criteria:
                print(f"    [大模型判断] {llm_criteria[0].name}...")
                llm_passed, llm_reason = await self._llm_judge(
                    task, result, original_request
                )
                criteria_results.append({
                    "name": llm_criteria[0].name,
                    "method": "llm_judge",
                    "passed": llm_passed,
                    "detail": llm_reason
                })
        else:
            # 程序化检查已失败，跳过大模型调用（节省成本）
            llm_reason = "程序化验收未通过，跳过大模型判断"

        # === 汇总报告 ===
        overall_passed = all_programmatic_passed and llm_passed

        # 从失败的条目中提取关键原因（用于重规划）
        failures = [cr for cr in criteria_results if not cr["passed"]]
        summary_reason = failures[0]["detail"] if failures else llm_reason

        if overall_passed:
            print(f"  [验证者] ✓ 验证通过: {summary_reason[:50]}...")
        else:
            print(f"  [验证者] ✗ 验证失败: {summary_reason[:50]}...")

        return {
            "status": "pass" if overall_passed else "fail",
            "reason": summary_reason,
            "criteria_results": criteria_results
        }

    async def _llm_judge(self, task: str, result: str,
                         original_request: str) -> Tuple[bool, str]:
        """大模型主观判断——只评估语义合理性，硬约束已由程序化检查覆盖"""
        prompt = f"""请从语义合理性角度评估以下执行结果。

整体任务目标：{original_request}

当前步骤任务：{task}

执行结果：{result}

注意：字数、格式等硬约束已由程序化检查单独验收，你只需要判断：
1. 结果内容是否与任务目标语义相关
2. 结果是否合理（无明显幻觉或错误）

如果语义合理，返回: {{"status": "pass", "reason": "判断理由"}}
如果不合理，返回: {{"status": "fail", "reason": "判断理由"}}"""

        response = self.client.call_model(
            prompt=prompt,
            system_prompt="你是一个严格但公正的质量审核员。只评估语义合理性。"
        )

        # 使用 json_utils 提取 JSON（比手动 find/rfind 更健壮）
        parsed = json_utils.extract_json_from_text(response)
        if parsed is None:
            return False, "无法从大模型响应中提取 JSON"

        # 验证必需字段存在
        if not json_utils.validate_json_structure(parsed, ["status", "reason"]):
            return False, f"验证结果缺少必需字段，实际返回: {list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__}"

        status = parsed.get("status", "fail").lower()
        reason = parsed.get("reason", "未提供原因")
        return status == "pass", reason


# ============================================================================
# 第五部分：PEV 运行时引擎
# ============================================================================

class PEVRuntime:
    """
    PEV 运行时引擎
    
    驱动整个 Plan-Execute-Verify 循环，包含：
    1. 循环控制与收敛保护
    2. 副作用管理与回滚
    3. 动态重规划触发
    4. 完整的状态追踪
    """
    
    def __init__(self, max_actions: int = 10, max_replans: int = 3):
        """
        初始化运行时
        
        Args:
            max_actions: 最大动作次数（收敛护栏）
            max_replans: 最大重规划次数
        """
        self.client = create_client()
        self.planner = Planner(self.client)
        self.executor = SideEffectExecutor(self.client)
        self.verifier = Verifier(self.client)
        self.max_actions = max_actions
        self.max_replans = max_replans

    async def run(self, query: str) -> TaskState:
        """
        执行完整的 PEV 循环
        
        核心流程：
        1. Plan - 规划任务步骤
        2. Execute - 执行当前步骤
        3. Verify - 验证执行结果
        4. 如果验证失败：Compensate (回滚) + Replan (重规划)
        5. 循环直到完成或达到限制
        """
        state = TaskState(user_request=query)
        state.started_at = datetime.now()
        
        print("\n" + "=" * 70)
        print("[PEV 运行时] 收到任务:")
        print(f"  {query}")
        print("=" * 70)
        
        # 1. 初始规划
        await self.planner.create_plan(state)
        
        if not state.current_plan:
            print("[PEV 运行时] 无法生成执行计划")
            state.completed_at = datetime.now()
            return state
        
        step_idx = 0
        action_count = 0
        
        # 2. 主循环：Execute-Verify-Replan
        print("\n" + "-" * 70)
        print("[PEV 运行时] 开始执行循环...")
        print("-" * 70)
        
        while step_idx < len(state.current_plan) and action_count < self.max_actions:
            current_task = state.current_plan[step_idx]
            action_count += 1
            
            print(f"\n[循环 #{action_count}] 步骤 {step_idx + 1}/{len(state.current_plan)}")
            print(f"  任务: {current_task[:70]}...")
            
            # Execute - 执行（传入前序步骤上下文）
            context = "\n".join([
                f"步骤「{s['task'][:40]}」→ {s['result'][:60]}"
                for s in state.completed_steps
            ])
            record = await self.executor.act(current_task, context=context)
            state.action_log.append(record)
            
            # Verify - 验证
            record.status = StepStatus.VERIFYING
            record.verified_at = datetime.now()
            report = await self.verifier.verify(current_task, record.result, state.user_request)
            
            if report["status"] == "pass":
                # 验证通过，记录并继续
                record.status = StepStatus.PASSED
                state.completed_steps.append({
                    "task": current_task,
                    "result": record.result
                })
                step_idx += 1
                print(f"  → 步骤完成，进入下一步")
                
            else:
                # 验证失败，回滚并重规划
                record.status = StepStatus.FAILED
                print(f"  → 验证失败，启动回滚与重规划...")
                
                # Compensate - 回滚副作用
                await self.executor.compensate(record)
                
                # 检查是否还能重规划
                if state.replan_count >= self.max_replans:
                    print(f"\n[PEV 运行时] 达到最大重规划次数 ({self.max_replans})，终止循环")
                    break
                
                # Replan - 重新规划
                await self.planner.replan(state, current_task, report["reason"])
                step_idx = 0  # 重置步骤索引，从新计划开始
        
        # 3. 循环结束，输出结果
        state.completed_at = datetime.now()
        
        print("\n" + "=" * 70)
        print("[PEV 运行时] 执行完成")
        print("=" * 70)
        
        # 输出最终状态
        print(f"\n{state.summary()}")
        
        print(f"\n[环境最终状态]:")
        db_state = self.executor.get_db_state()
        print(f"  虚拟DB记录数: {len(db_state['records'])}")
        for i, rec in enumerate(db_state['records'], 1):
            print(f"    {i}. {rec['task'][:40]}...")

        # 显示通过工具写入的数据库记录
        tool_db = self.executor.tool_manager.get_db_records()
        if tool_db:
            print(f"\n[数据库写入结果] ({len(tool_db)} 条记录):")
            for rec in tool_db:
                print(f"  [{rec['id']}] {rec['content']}  (标签: {rec['tag']})")
        
        if state.completed_steps:
            print(f"\n[已完成步骤]:")
            for i, step in enumerate(state.completed_steps, 1):
                print(f"  {i}. {step['task'][:50]}... → {step['result'][:30]}...")
        
        if state.feedback_history:
            print(f"\n[反馈历史] ({len(state.feedback_history)} 条):")
            for fb in state.feedback_history[-3:]:  # 只显示最近3条
                print(f"  - {fb[:70]}...")
        
        return state


# ============================================================================
# 主程序入口
# ============================================================================

async def main():
    """演示 PEV 模式的完整执行流程"""
    runtime = PEVRuntime(max_actions=10, max_replans=3)
    
    # 测试任务：涉及副作用的任务，便于展示回滚机制
    user_query = "请在数据库记录中添加一条关于今天天气的诗句，要求字数正好是 7 个字。"
    
    state = await runtime.run(user_query)
    
    # 输出详细的执行日志
    print("\n" + "=" * 70)
    print("[调试信息] 动作日志详情:")
    print("=" * 70)
    for i, record in enumerate(state.action_log, 1):
        duration = ""
        if record.executed_at and record.verified_at:
            duration = f" ({(record.verified_at - record.executed_at).total_seconds():.2f}s)"
        status_icon = {
            StepStatus.PASSED: "✓",
            StepStatus.FAILED: "✗",
            StepStatus.ROLLED_BACK: "↩"
        }.get(record.status, "?")
        print(f"  [{status_icon}] 动作 {i}: {record.task[:50]}...{duration}")
        print(f"      状态: {record.status.value} | 结果: {record.result[:40]}...")


if __name__ == "__main__":
    asyncio.run(main())
