#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 智能体可信性设计
决策链追踪系统的测试用例
"""

import unittest
import tempfile
import os
from unittest.mock import patch, MagicMock

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import decision_chain_tracking_demo as decision_demo
from decision_chain_tracking_demo import (
    DecisionStep,
    DecisionTracker,
    MultiAgentSystem,
    DecisionType,
    ConfidenceLevel,
)


class TestDecisionStep(unittest.TestCase):
    """测试 DecisionStep 类"""

    def test_default_model_config_file_points_to_companion_code_root(self):
        """测试直接运行脚本时默认读取 companion_code/model_configs.json"""
        self.assertTrue(decision_demo.DEFAULT_MODEL_CONFIG_FILE.endswith("companion_code/model_configs.json"))
        self.assertEqual(os.environ.get("MODEL_CONFIG_FILE"), decision_demo.DEFAULT_MODEL_CONFIG_FILE)

    def test_initialization(self):
        """测试 DecisionStep 初始化"""
        step = DecisionStep(
            step_id="step_001",
            agent_name="测试智能体",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={"test": "data"},
            output_data={"result": "success"},
            reasoning="测试理由",
            confidence=0.85,
            dependencies=["step_000"],
        )

        self.assertEqual(step.step_id, "step_001")
        self.assertEqual(step.agent_name, "测试智能体")
        self.assertEqual(step.decision_type, DecisionType.TASK_DECOMPOSITION)
        self.assertEqual(step.input_data, {"test": "data"})
        self.assertEqual(step.output_data, {"result": "success"})
        self.assertEqual(step.reasoning, "测试理由")
        self.assertEqual(step.confidence, 0.85)
        self.assertEqual(step.dependencies, ["step_000"])
        self.assertIsInstance(step.timestamp, str)

    def test_confidence_level_high(self):
        """测试高置信度等级"""
        step = DecisionStep(
            step_id="step_001",
            agent_name="智能体",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={},
            output_data={},
            reasoning="",
            confidence=0.9,
        )
        self.assertEqual(step._get_confidence_level(), ConfidenceLevel.HIGH.value)

    def test_confidence_level_medium(self):
        """测试中置信度等级"""
        step = DecisionStep(
            step_id="step_001",
            agent_name="智能体",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={},
            output_data={},
            reasoning="",
            confidence=0.7,
        )
        self.assertEqual(step._get_confidence_level(), ConfidenceLevel.MEDIUM.value)

    def test_confidence_level_low(self):
        """测试低置信度等级"""
        step = DecisionStep(
            step_id="step_001",
            agent_name="智能体",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={},
            output_data={},
            reasoning="",
            confidence=0.4,
        )
        self.assertEqual(step._get_confidence_level(), ConfidenceLevel.LOW.value)

    def test_to_dict(self):
        """测试 to_dict 方法"""
        step = DecisionStep(
            step_id="step_001",
            agent_name="测试智能体",
            decision_type=DecisionType.TASK_EXECUTION,
            input_data={"input": "value"},
            output_data={"output": "result"},
            reasoning="测试推理",
            confidence=0.85,
            dependencies=["step_000"],
        )

        result = step.to_dict()

        self.assertEqual(result["decision_type"], DecisionType.TASK_EXECUTION.value)
        self.assertEqual(result["confidence_level"], ConfidenceLevel.HIGH.value)


class TestDecisionTracker(unittest.TestCase):
    """测试 DecisionTracker 类"""

    def setUp(self):
        self.tracker = DecisionTracker()

    def test_record_decision(self):
        """测试记录决策"""
        step_id = self.tracker.record_decision(
            agent_name="测试智能体",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={"task": "测试任务"},
            output_data={"subtasks": ["子任务1", "子任务2"]},
            reasoning="分解为两个子任务",
            confidence=0.9,
        )

        self.assertEqual(step_id, "step_001")
        self.assertEqual(len(self.tracker.decision_chain), 1)
        self.assertEqual(self.tracker.decision_chain[0].agent_name, "测试智能体")

    def test_get_chain_summary_empty(self):
        """测试获取空决策链摘要"""
        self.assertIn("决策链为空", self.tracker.get_chain_summary())

    def test_visualize_chain_empty(self):
        """测试空决策链可视化"""
        self.assertIn("决策链为空", self.tracker.visualize_chain())

    @patch("builtins.print")
    def test_export_to_json(self, mock_print):
        """测试导出 JSON 功能"""
        self.tracker.record_decision(
            agent_name="测试智能体",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={"task": "测试任务"},
            output_data={"subtasks": ["子任务1"]},
            reasoning="测试推理",
            confidence=0.85,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "chain.json")
            self.tracker.export_to_json(filepath)
            self.assertTrue(os.path.exists(filepath))
            mock_print.assert_called_once()


class TestMultiAgentSystem(unittest.TestCase):
    """测试 MultiAgentSystem 类"""

    @patch("decision_chain_tracking_demo.validate_config")
    def test_initialization_rejects_local_mode(self, mock_validate):
        """测试第7章 demo 不允许本地模拟模式"""
        mock_validate.return_value = True
        with self.assertRaises(ValueError):
            MultiAgentSystem(use_llm=False)

    @patch("decision_chain_tracking_demo.validate_config")
    def test_initialization_requires_real_llm_config(self, mock_validate):
        """测试未配置模型时直接报错，不回退到本地模式"""
        mock_validate.return_value = False

        with self.assertRaises(RuntimeError):
            MultiAgentSystem(use_llm=True)

    @patch("decision_chain_tracking_demo.call_model")
    @patch("decision_chain_tracking_demo.validate_config")
    def test_process_user_request(self, mock_validate, mock_call):
        """测试处理用户请求时完整走 LLM 决策链"""
        mock_validate.return_value = True
        mock_call.side_effect = [
            '["收集数据", "分析数据"]',
            '{"收集数据": "数据采集智能体", "分析数据": "分析智能体"}',
            "结果：已完成收集\n理由：由数据采集智能体负责数据获取",
            "结果：已完成分析\n理由：由分析智能体负责趋势分析",
            "最终综合报告",
            "自然语言解释",
            "审计摘要",
        ]
        system = MultiAgentSystem(use_llm=True)

        system.process_user_request("分析销售数据")

        steps = system.tracker.decision_chain
        self.assertEqual(len(steps), 5)
        self.assertEqual(steps[0].decision_type, DecisionType.TASK_DECOMPOSITION)
        self.assertEqual(steps[1].decision_type, DecisionType.AGENT_ASSIGNMENT)
        self.assertTrue(all(step.decision_type == DecisionType.TASK_EXECUTION for step in steps[2:4]))
        self.assertEqual(steps[-1].decision_type, DecisionType.RESULT_SYNTHESIS)
        self.assertEqual(mock_call.call_count, 7)

    @patch("decision_chain_tracking_demo.validate_config")
    def test_initialization_uses_global_provider(self, mock_validate):
        """测试初始化使用全局默认 provider 配置"""
        mock_validate.return_value = True

        MultiAgentSystem(use_llm=True)

        mock_validate.assert_called_with()

    @patch("decision_chain_tracking_demo.call_model")
    @patch("decision_chain_tracking_demo.validate_config")
    def test_process_user_request_with_dependencies(self, mock_validate, mock_call):
        """测试依赖关系来自真实 LLM 链路"""
        mock_validate.return_value = True
        mock_call.side_effect = [
            '["步骤1", "步骤2"]',
            '{"步骤1": "通用智能体", "步骤2": "通用智能体"}',
            "结果：R1\n理由：执行步骤1",
            "结果：R2\n理由：执行步骤2",
            "Summary",
            "Exp",
            "Distilled",
        ]
        system = MultiAgentSystem(use_llm=True)

        system.process_user_request("测试依赖追踪")
        steps = system.tracker.decision_chain

        self.assertIn(steps[0].step_id, steps[1].dependencies)
        self.assertIn(steps[1].step_id, steps[2].dependencies)
        self.assertIn(steps[1].step_id, steps[3].dependencies)
        self.assertEqual(steps[-1].dependencies, [steps[1].step_id, steps[2].step_id, steps[3].step_id])

    @patch("decision_chain_tracking_demo.call_model")
    @patch("decision_chain_tracking_demo.validate_config")
    def test_distill_reasoning_uses_llm(self, mock_validate, mock_call):
        """测试推理蒸馏必须走真实 LLM 调用"""
        mock_validate.return_value = True
        mock_call.return_value = "蒸馏后的审计摘要"

        system = MultiAgentSystem(use_llm=True)
        result = system.distill_reasoning("原始推理草稿")

        self.assertEqual(result, "蒸馏后的审计摘要")
        mock_call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
