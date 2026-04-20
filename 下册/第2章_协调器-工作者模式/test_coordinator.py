"""
协调器-工作者模式测试文件

测试增强版协调器系统的各个组件：
- Worker 工作者执行
- Orchestrator 任务分解、路由、执行、聚合
- SubTask 状态管理
- 错误处理与重试机制
- 质量检查与重规划机制
"""

import pytest
import asyncio
import json
from datetime import datetime
from unittest.mock import MagicMock, AsyncMock, patch

from orchestrator_worker_scratch_demo import (
    Orchestrator, Worker, SubTask, TaskStatus, OrchestrationResult
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_model_client():
    """Mock ModelClient 以避免真实 API 调用"""
    with patch('orchestrator_worker_scratch_demo.create_client') as mock_create:
        mock_client = MagicMock()
        mock_create.return_value = mock_client
        yield mock_client


# ============================================================================
# 数据模型测试
# ============================================================================

class TestSubTask:
    """SubTask 数据模型测试"""

    def test_subtask_creation(self):
        """测试子任务创建"""
        task = SubTask(
            id="test-001",
            worker_type="collector",
            content="收集天气数据"
        )
        assert task.id == "test-001"
        assert task.status == TaskStatus.PENDING
        assert task.result is None
        assert task.retries == 0

    def test_subtask_status_transition(self):
        """测试状态转换"""
        task = SubTask(id="t1", worker_type="writer", content="写文章")

        task.status = TaskStatus.IN_PROGRESS
        assert task.status == TaskStatus.IN_PROGRESS

        task.status = TaskStatus.COMPLETED
        task.result = "完成"
        assert task.status == TaskStatus.COMPLETED

    def test_subtask_replan_fields(self):
        """测试子任务重规划相关字段的默认值"""
        task = SubTask(id="t1", worker_type="analyst", content="分析数据")
        assert task.replan_count == 0
        assert task.original_content is None
        assert task.quality_score is None
        assert task.quality_feedback is None

    def test_subtask_needs_replan_status(self):
        """测试 NEEDS_REPLAN 状态"""
        task = SubTask(id="t1", worker_type="collector", content="任务")
        task.status = TaskStatus.NEEDS_REPLAN
        assert task.status == TaskStatus.NEEDS_REPLAN
        assert task.status.value == "needs_replan"


class TestOrchestrationResult:
    """OrchestrationResult 数据模型测试"""

    def test_duration_calculation(self):
        """测试执行时长计算"""
        result = OrchestrationResult(request="测试请求")
        result.started_at = datetime(2025, 1, 1, 10, 0, 0)
        result.completed_at = datetime(2025, 1, 1, 10, 0, 5)

        assert result.duration_seconds == 5.0

    def test_summary_generation(self):
        """测试摘要生成"""
        result = OrchestrationResult(request="测试")
        result.sub_tasks = [
            SubTask(id="1", worker_type="collector", content="t1", status=TaskStatus.COMPLETED),
            SubTask(id="2", worker_type="writer", content="t2", status=TaskStatus.COMPLETED),
            SubTask(id="3", worker_type="analyst", content="t3", status=TaskStatus.FAILED),
        ]
        result.success = True
        result.started_at = datetime(2025, 1, 1, 10, 0, 0)
        result.completed_at = datetime(2025, 1, 1, 10, 0, 10)

        summary = result.summary()
        assert "成功" in summary
        assert "2 完成" in summary
        assert "1 失败" in summary

    def test_summary_with_feedback_history(self):
        """测试含反馈动作信息的摘要"""
        result = OrchestrationResult(request="测试")
        result.sub_tasks = [
            SubTask(id="1", worker_type="collector", content="t1", status=TaskStatus.COMPLETED),
        ]
        result.success = True
        result.started_at = datetime(2025, 1, 1, 10, 0, 0)
        result.completed_at = datetime(2025, 1, 1, 10, 0, 10)
        result.replan_history = [{"round": 1, "trigger": "任务失败"}]

        summary = result.summary()
        assert "反馈动作: 1 次" in summary

    def test_summary_without_replan(self):
        """测试无重规划时摘要不包含重规划信息"""
        result = OrchestrationResult(request="测试")
        result.sub_tasks = [
            SubTask(id="1", worker_type="collector", content="t1", status=TaskStatus.COMPLETED),
        ]
        result.success = True
        result.started_at = datetime(2025, 1, 1, 10, 0, 0)
        result.completed_at = datetime(2025, 1, 1, 10, 0, 10)

        summary = result.summary()
        assert "重规划" not in summary

    def test_needs_replan_counted_as_failed(self):
        """测试 NEEDS_REPLAN 状态计入失败数"""
        result = OrchestrationResult(request="测试")
        result.sub_tasks = [
            SubTask(id="1", worker_type="collector", content="t1", status=TaskStatus.COMPLETED),
            SubTask(id="2", worker_type="analyst", content="t2", status=TaskStatus.NEEDS_REPLAN),
        ]
        result.success = True

        summary = result.summary()
        assert "1 完成" in summary
        assert "1 失败" in summary


# ============================================================================
# Worker 测试
# ============================================================================

class TestWorker:
    """Worker 工作者测试"""

    def test_worker_uses_repo_default_model_provider(self):
        """测试工作者初始化时不硬编码 provider"""
        with patch("orchestrator_worker_scratch_demo.create_client") as mock_create:
            mock_create.return_value = MagicMock()

            Worker("Expert", "分析师", "数据分析和报告生成")

        mock_create.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_worker_execute(self, mock_model_client):
        """测试工作者执行任务"""
        worker = Worker("TestWorker", "测试专家", "测试能力描述")
        worker.client.call_model.return_value = "任务完成结果"

        result = await worker.execute("执行测试任务")

        assert "TestWorker" in result
        assert "任务完成结果" in result
        worker.client.call_model.assert_called_once()

    def test_worker_capability(self, mock_model_client):
        """测试工作者能力属性"""
        worker = Worker("Expert", "分析师", "数据分析和报告生成")

        assert worker.name == "Expert"
        assert worker.specialty == "分析师"
        assert worker.capability == "数据分析和报告生成"


# ============================================================================
# Orchestrator 测试
# ============================================================================

class TestOrchestrator:
    """Orchestrator 协调器测试"""

    def test_orchestrator_uses_repo_default_model_provider(self):
        """测试协调器及工作者池初始化时不硬编码 provider"""
        with patch("orchestrator_worker_scratch_demo.create_client") as mock_create, \
             patch("orchestrator_worker_scratch_demo.MCPClientWrapper"):
            mock_create.return_value = MagicMock()

            Orchestrator()

        assert len(mock_create.call_args_list) == 4
        for call in mock_create.call_args_list:
            assert call.args == ()
            assert "provider" not in call.kwargs

    @pytest.mark.asyncio
    async def test_plan_success(self, mock_model_client):
        """测试任务分解成功"""
        orchestrator = Orchestrator()

        mock_plan = [
            {"worker_type": "collector", "content": "收集天气数据"},
            {"worker_type": "writer", "content": "撰写报告"}
        ]
        orchestrator.client.call_model.return_value = json.dumps(mock_plan)

        sub_tasks = await orchestrator.plan("帮我分析天气")

        assert len(sub_tasks) == 2
        assert sub_tasks[0].worker_type == "collector"
        assert sub_tasks[1].worker_type == "writer"
        assert all(isinstance(t, SubTask) for t in sub_tasks)

    @pytest.mark.asyncio
    async def test_plan_with_markdown_json(self, mock_model_client):
        """测试解析带 Markdown 包装的 JSON"""
        orchestrator = Orchestrator()

        mock_response = """```json
[{"worker_type": "collector", "content": "收集"}]
```"""
        orchestrator.client.call_model.return_value = mock_response

        sub_tasks = await orchestrator.plan("测试请求")

        assert len(sub_tasks) == 1
        assert sub_tasks[0].worker_type == "collector"

    @pytest.mark.asyncio
    async def test_plan_derives_dependencies_for_weather_pipeline(self, mock_model_client):
        """测试章节案例默认推导 collector -> analyst -> writer 依赖"""
        orchestrator = Orchestrator()

        mock_plan = [
            {"worker_type": "collector", "content": "收集天气数据"},
            {"worker_type": "analyst", "content": "分析天气差异"},
            {"worker_type": "writer", "content": "撰写天气报告"},
        ]
        orchestrator.client.call_model.return_value = json.dumps(mock_plan)

        sub_tasks = await orchestrator.plan("帮我分析天气")

        assert len(sub_tasks) == 3
        assert getattr(sub_tasks[0], "depends_on", None) == []
        assert getattr(sub_tasks[1], "depends_on", None) == [sub_tasks[0].id]
        assert getattr(sub_tasks[2], "depends_on", None) == [sub_tasks[1].id]

    @pytest.mark.asyncio
    async def test_plan_failure_handling(self, mock_model_client):
        """测试计划解析失败处理"""
        orchestrator = Orchestrator()
        orchestrator.client.call_model.return_value = "这不是有效的 JSON"

        sub_tasks = await orchestrator.plan("测试请求")

        assert sub_tasks == []

    def test_select_worker(self, mock_model_client):
        """测试工作者选择"""
        orchestrator = Orchestrator()

        sub_task = SubTask(id="t1", worker_type="collector", content="收集任务")
        worker = orchestrator.select_worker(sub_task)

        assert worker is not None
        assert worker.name == "WeatherCollector"
        assert sub_task.assigned_worker == "WeatherCollector"

    def test_select_worker_unknown_type(self, mock_model_client):
        """测试选择未知工作者类型"""
        orchestrator = Orchestrator()

        sub_task = SubTask(id="t1", worker_type="unknown_type", content="任务")
        worker = orchestrator.select_worker(sub_task)

        assert worker is None

    @pytest.mark.asyncio
    async def test_execute_subtask_success(self, mock_model_client):
        """测试子任务执行成功"""
        orchestrator = Orchestrator()

        # Mock 工作者的 client
        for w in orchestrator.workers.values():
            w.client.call_model.return_value = "执行结果"

        sub_task = SubTask(id="t1", worker_type="collector", content="收集任务")
        result = await orchestrator.execute_subtask(sub_task)

        assert result.status == TaskStatus.COMPLETED
        assert result.result is not None
        assert result.started_at is not None
        assert result.completed_at is not None

    @pytest.mark.asyncio
    async def test_execute_subtask_unknown_worker(self, mock_model_client):
        """测试执行子任务时工作者不存在"""
        orchestrator = Orchestrator()

        sub_task = SubTask(id="t1", worker_type="nonexistent", content="任务")
        result = await orchestrator.execute_subtask(sub_task)

        assert result.status == TaskStatus.FAILED
        assert "未找到工作者" in result.error

    @pytest.mark.asyncio
    async def test_full_run_flow(self, mock_model_client):
        """测试完整执行流程（所有任务一次通过，不触发重规划）"""
        orchestrator = Orchestrator()

        plan_response = json.dumps([
            {"worker_type": "collector", "content": "收集任务"}
        ])

        # 动态返回：plan → quality_check(通过) → aggregation
        call_count = [0]
        def mock_orchestrator_calls(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return plan_response
            elif "质量" in (prompt or ""):
                return '{"acceptable": true, "score": 0.9, "feedback": "结果良好"}'
            return "最终聚合结果"

        orchestrator.client.call_model.side_effect = mock_orchestrator_calls

        for w in orchestrator.workers.values():
            w.client.call_model.return_value = "工作者执行结果"

        result = await orchestrator.run("用户请求")

        assert isinstance(result, OrchestrationResult)
        assert result.request == "用户请求"
        assert len(result.sub_tasks) == 1
        assert result.final_output is not None
        assert result.success is True
        assert len(result.replan_history) == 0

    @pytest.mark.asyncio
    async def test_run_passes_dependency_results_and_prefers_writer_output(self, mock_model_client):
        """测试运行时会把上游结果传给下游，并优先使用 writer 结果作为最终输出"""
        orchestrator = Orchestrator(max_retries=0, max_replans=0)

        plan_response = json.dumps([
            {"worker_type": "collector", "content": "收集天气数据"},
            {"worker_type": "analyst", "content": "分析天气差异"},
            {"worker_type": "writer", "content": "撰写天气报告"},
        ])

        def orchestrator_calls(prompt, **kwargs):
            if "请将以下用户请求分解" in (prompt or ""):
                return plan_response
            if "请快速评估以下子任务" in (prompt or ""):
                return '{"acceptable": true, "score": 0.9, "feedback": "结果良好"}'
            return "不应走到聚合阶段"

        orchestrator.client.call_model.side_effect = orchestrator_calls

        async def collector_execute(task):
            assert "上游任务结果" not in task
            return "[WeatherCollector]: 北京小雨，上海多云，深圳晴热"

        async def analyst_execute(task):
            assert "上游任务结果" in task
            assert "WeatherCollector" in task
            assert "北京小雨" in task
            return "[AnalysisExpert]: 深圳最热，北京最冷，上海最舒适"

        async def writer_execute(task):
            assert "上游任务结果" in task
            assert "AnalysisExpert" in task
            assert "深圳最热" in task
            return "[ReportWriter]: 最终天气报告"

        orchestrator.workers["collector"].execute = collector_execute
        orchestrator.workers["analyst"].execute = analyst_execute
        orchestrator.workers["writer"].execute = writer_execute

        result = await orchestrator.run("测试请求")

        assert result.success is True
        assert result.final_output == "最终天气报告"


# ============================================================================
# 重试机制测试
# ============================================================================

class TestRetryMechanism:
    """重试机制测试"""

    @pytest.mark.asyncio
    async def test_retry_on_failure(self, mock_model_client):
        """测试失败后重试"""
        orchestrator = Orchestrator(max_retries=2)

        # 模拟第一次失败，第二次成功
        call_count = 0
        def mock_execute(prompt, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("临时错误")
            return "成功结果"

        worker = orchestrator.workers["collector"]
        worker.client.call_model.side_effect = mock_execute

        sub_task = SubTask(id="t1", worker_type="collector", content="任务")
        result = await orchestrator.execute_with_retry(sub_task)

        # 应该重试后成功
        assert result.retries >= 1

    @pytest.mark.asyncio
    async def test_retry_exhausted_sets_needs_replan(self, mock_model_client):
        """测试重试耗尽后设置为 NEEDS_REPLAN"""
        orchestrator = Orchestrator(max_retries=1)

        worker = orchestrator.workers["collector"]
        worker.client.call_model.side_effect = Exception("持续失败")

        sub_task = SubTask(id="t1", worker_type="collector", content="任务")
        result = await orchestrator.execute_with_retry(sub_task)

        assert result.status == TaskStatus.NEEDS_REPLAN


# ============================================================================
# 质量检查测试
# ============================================================================

class TestQualityCheck:
    """质量检查机制测试"""

    @pytest.mark.asyncio
    async def test_quality_check_accepts_good_result(self, mock_model_client):
        """测试质量检查接受良好结果"""
        orchestrator = Orchestrator()
        orchestrator.client.call_model.return_value = '{"acceptable": true, "score": 0.9, "feedback": "结果良好"}'

        task = SubTask(
            id="t1", worker_type="writer", content="写文章",
            status=TaskStatus.COMPLETED, result="一篇关于天气的高质量分析报告"
        )
        ok, feedback, score = orchestrator.quality_check(task)

        assert ok is True
        assert score == 0.9
        assert feedback == "结果良好"

    @pytest.mark.asyncio
    async def test_quality_check_rejects_bad_result(self, mock_model_client):
        """测试质量检查拒绝低质量结果"""
        orchestrator = Orchestrator()
        orchestrator.client.call_model.return_value = '{"acceptable": false, "score": 0.3, "feedback": "内容与任务不相关"}'

        task = SubTask(
            id="t1", worker_type="writer", content="写天气报告",
            status=TaskStatus.COMPLETED, result="完全无关的内容"
        )
        ok, feedback, score = orchestrator.quality_check(task)

        assert ok is False
        assert score == 0.3

    @pytest.mark.asyncio
    async def test_quality_check_tolerant_on_parse_failure(self, mock_model_client):
        """测试质量检查在 JSON 解析失败时宽容处理"""
        orchestrator = Orchestrator()
        orchestrator.client.call_model.return_value = "这不是JSON"

        task = SubTask(
            id="t1", worker_type="writer", content="任务",
            status=TaskStatus.COMPLETED, result="有结果"
        )
        ok, feedback, score = orchestrator.quality_check(task)

        # 解析失败时应默认接受
        assert ok is True
        assert "默认接受" in feedback

    @pytest.mark.asyncio
    async def test_quality_check_rejects_empty_result(self, mock_model_client):
        """测试质量检查拒绝空结果"""
        orchestrator = Orchestrator()

        task = SubTask(
            id="t1", worker_type="writer", content="任务",
            status=TaskStatus.COMPLETED, result=None
        )
        ok, feedback, score = orchestrator.quality_check(task)

        assert ok is False
        assert score == 0.0


# ============================================================================
# 重规划机制测试
# ============================================================================

class TestReplanMechanism:
    """重规划机制测试"""

    @pytest.mark.asyncio
    async def test_replan_on_task_failure(self, mock_model_client):
        """测试任务失败后触发重规划"""
        orchestrator = Orchestrator(max_retries=0, max_replans=1)

        # 由于 mock fixture 让 orchestrator 和 worker 共享同一个 client mock，
        # 需要用一个统一的 side_effect 按调用顺序处理所有请求
        call_count = [0]
        def unified_response(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # plan()
                return json.dumps([{"worker_type": "collector", "content": "收集数据"}])
            elif call_count[0] == 2:
                # worker.execute() 第一次 → 失败
                raise Exception("第一次失败")
            elif call_count[0] == 3:
                # replan_failed_tasks()
                return json.dumps([{"original_id": "xxx", "worker_type": "collector", "content": "缩小范围收集数据"}])
            elif call_count[0] == 4:
                # worker.execute() 第二次 → 成功
                return "[WeatherCollector]: 成功收集到天气数据"
            elif "质量" in (prompt or ""):
                # quality_check()
                return '{"acceptable": true, "score": 0.8, "feedback": "ok"}'
            else:
                # aggregation
                return "聚合结果"

        orchestrator.client.call_model.side_effect = unified_response

        result = await orchestrator.run("测试请求")

        assert result.success is True
        assert len(result.replan_history) == 1
        assert result.replan_history[0]["trigger"] == "task_failed"
        assert result.replan_history[0]["action"] == "replace"
        assert "task_id" in result.replan_history[0]

    @pytest.mark.asyncio
    async def test_no_replan_when_all_succeed(self, mock_model_client):
        """测试所有任务成功且质量通过时不触发重规划"""
        orchestrator = Orchestrator()

        call_count = [0]
        def dynamic_response(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return json.dumps([{"worker_type": "collector", "content": "任务"}])
            elif "质量" in (prompt or ""):
                return '{"acceptable": true, "score": 0.8, "feedback": "ok"}'
            return "最终结果"

        orchestrator.client.call_model.side_effect = dynamic_response
        for w in orchestrator.workers.values():
            w.client.call_model.return_value = "结果"

        result = await orchestrator.run("测试")

        assert len(result.replan_history) == 0

    @pytest.mark.asyncio
    async def test_max_replans_limit(self, mock_model_client):
        """测试最大重规划次数限制"""
        orchestrator = Orchestrator(max_retries=0, max_replans=1)

        # Worker 全部失败
        for w in orchestrator.workers.values():
            w.client.call_model.side_effect = Exception("持续失败")

        # orchestrator 的 side_effect 必须在 worker 之后设置
        call_count = [0]
        def dynamic_response(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return json.dumps([{"worker_type": "collector", "content": "任务"}])
            elif "失败任务" in (prompt or ""):
                return json.dumps([{"original_id": "xxx", "worker_type": "collector", "content": "替代任务"}])
            elif "质量" in (prompt or ""):
                return '{"acceptable": true, "score": 0.5, "feedback": "ok"}'
            return "结果"

        orchestrator.client.call_model.side_effect = dynamic_response

        result = await orchestrator.run("测试")

        # 最多只应有一次重规划记录
        assert len(result.replan_history) <= 1

    @pytest.mark.asyncio
    async def test_adjust_task_modifies_content(self, mock_model_client):
        """测试 adjust_task 修改任务内容"""
        orchestrator = Orchestrator()
        orchestrator.client.call_model.return_value = "更具体的任务描述：请详细分析三个城市的温度差异"

        task = SubTask(
            id="t1", worker_type="analyst", content="分析数据",
            status=TaskStatus.COMPLETED, result="数据不足",
            quality_feedback="分析过于笼统"
        )

        adjusted = await orchestrator.adjust_task(task)

        assert adjusted.original_content == "分析数据"
        assert adjusted.content == "更具体的任务描述：请详细分析三个城市的温度差异"
        assert adjusted.replan_count == 1
        assert adjusted.status == TaskStatus.PENDING
        assert adjusted.result is None


# ============================================================================
# 分区辅助方法测试
# ============================================================================

class TestPartitionTasks:
    """_partition_tasks 辅助方法测试"""

    def test_partition_all_completed(self, mock_model_client):
        """测试全部完成时的分区"""
        orchestrator = Orchestrator()
        tasks = [
            SubTask(id="1", worker_type="collector", content="t1", status=TaskStatus.COMPLETED),
            SubTask(id="2", worker_type="analyst", content="t2", status=TaskStatus.COMPLETED),
        ]
        completed, needs_attention = orchestrator._partition_tasks(tasks)
        assert len(completed) == 2
        assert len(needs_attention) == 0

    def test_partition_mixed(self, mock_model_client):
        """测试混合状态时的分区"""
        orchestrator = Orchestrator()
        tasks = [
            SubTask(id="1", worker_type="collector", content="t1", status=TaskStatus.COMPLETED),
            SubTask(id="2", worker_type="analyst", content="t2", status=TaskStatus.FAILED),
            SubTask(id="3", worker_type="writer", content="t3", status=TaskStatus.NEEDS_REPLAN),
            SubTask(id="4", worker_type="collector", content="t4", status=TaskStatus.PENDING),
        ]
        completed, needs_attention = orchestrator._partition_tasks(tasks)
        assert len(completed) == 1
        assert len(needs_attention) == 2  # FAILED + NEEDS_REPLAN
        assert needs_attention[0].id == "2"
        assert needs_attention[1].id == "3"


# ============================================================================
# 动态协调机制测试
# ============================================================================

class TestDynamicCoordination:
    """动态协调模式测试——验证实时监控和即时响应行为"""

    @pytest.mark.asyncio
    async def test_handle_completed_task_quality_pass(self, mock_model_client):
        """测试任务完成并通过质量检查——不需要重新执行"""
        orchestrator = Orchestrator()
        orchestrator.client.call_model.return_value = (
            '{"acceptable": true, "score": 0.9, "feedback": "ok"}'
        )

        task = SubTask(
            id="t1", worker_type="collector", content="任务",
            status=TaskStatus.COMPLETED, result="好结果"
        )

        result = await orchestrator._handle_completed_task(task, [task], "请求", 0)

        assert result is None  # 已接受，无需重新执行
        assert task.quality_score == 0.9
        assert task.quality_feedback == "ok"

    @pytest.mark.asyncio
    async def test_handle_completed_task_quality_fail_adjusts(self, mock_model_client):
        """测试质量检查不通过时立即调整任务"""
        orchestrator = Orchestrator()

        call_count = [0]
        def mock_calls(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # quality_check
                return '{"acceptable": false, "score": 0.3, "feedback": "太笼统"}'
            else:
                # adjust_task
                return "更具体的任务描述"

        orchestrator.client.call_model.side_effect = mock_calls

        task = SubTask(
            id="t1", worker_type="analyst", content="分析",
            status=TaskStatus.COMPLETED, result="笼统的结果"
        )

        result = await orchestrator._handle_completed_task(task, [task], "请求", 0)

        assert result is not None
        assert result.id == "t1"  # 同一个任务，只是被调整了描述
        assert result.status == TaskStatus.PENDING
        assert result.replan_count == 1

    @pytest.mark.asyncio
    async def test_handle_completed_task_needs_replan(self, mock_model_client):
        """测试 NEEDS_REPLAN 任务立即触发重规划"""
        orchestrator = Orchestrator(max_replans=1)
        orchestrator.client.call_model.return_value = json.dumps([
            {"original_id": "t1", "worker_type": "collector", "content": "替代任务"}
        ])

        task = SubTask(
            id="t1", worker_type="collector", content="原任务",
            status=TaskStatus.NEEDS_REPLAN, error="执行失败"
        )
        all_tasks = [task]

        result = await orchestrator._handle_completed_task(task, all_tasks, "请求", 0)

        assert result is not None
        assert result.id != "t1"  # 新生成的替代任务
        assert len(all_tasks) == 2  # 原始任务 + 替代任务

    @pytest.mark.asyncio
    async def test_handle_completed_task_respects_replan_limit(self, mock_model_client):
        """测试达到重规划上限时不再重规划"""
        orchestrator = Orchestrator(max_replans=1)
        orchestrator.client.call_model.return_value = json.dumps([
            {"original_id": "t1", "worker_type": "collector", "content": "替代任务"}
        ])

        task = SubTask(
            id="t1", worker_type="collector", content="原任务",
            status=TaskStatus.NEEDS_REPLAN, error="执行失败"
        )

        # total_replan_actions 已达上限
        result = await orchestrator._handle_completed_task(task, [task], "请求", 1)

        assert result is None  # 不会生成替代任务

    @pytest.mark.asyncio
    async def test_dynamic_replan_history_format(self, mock_model_client):
        """测试动态模式的重规划历史记录格式"""
        orchestrator = Orchestrator(max_retries=0, max_replans=1)

        call_count = [0]
        def unified_response(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # plan()
                return json.dumps([
                    {"worker_type": "collector", "content": "收集数据"}
                ])
            elif call_count[0] == 2:
                # worker execute → 失败
                raise Exception("第一次失败")
            elif call_count[0] == 3:
                # replan_failed_tasks()
                return json.dumps([
                    {"original_id": "xxx", "worker_type": "collector",
                     "content": "缩小范围收集数据"}
                ])
            else:
                # worker execute (replacement) + quality_check + aggregation
                return "成功结果"

        orchestrator.client.call_model.side_effect = unified_response

        result = await orchestrator.run("测试请求")

        assert len(result.replan_history) == 1
        entry = result.replan_history[0]
        assert entry["trigger"] == "task_failed"
        assert entry["action"] == "replace"
        assert "task_id" in entry
        assert "new_task_id" in entry

    @pytest.mark.asyncio
    async def test_full_run_dynamic_no_replan(self, mock_model_client):
        """测试动态模式下所有任务一次通过（不触发重规划）"""
        orchestrator = Orchestrator()

        call_count = [0]
        def dynamic_response(prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                return json.dumps([
                    {"worker_type": "collector", "content": "任务1"},
                    {"worker_type": "analyst", "content": "任务2"}
                ])
            elif "评估" in (prompt or ""):
                return '{"acceptable": true, "score": 0.8, "feedback": "ok"}'
            else:
                return "结果"

        orchestrator.client.call_model.side_effect = dynamic_response
        for w in orchestrator.workers.values():
            w.client.call_model.return_value = "工作者结果"

        result = await orchestrator.run("多任务请求")

        assert result.success is True
        assert len(result.replan_history) == 0
        # 两个任务都应完成
        completed = [t for t in result.sub_tasks if t.status == TaskStatus.COMPLETED]
        assert len(completed) == 2


# ============================================================================
# 运行测试
# ============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
