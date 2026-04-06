#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 智能体可解释性与透明度设计
置信度评估与不确定性管理的测试用例

测试覆盖：
- UncertaintySource 枚举
- EscalationLevel 枚举
- ConfidenceScore 类
- ConfidenceAwareAgent 类
"""

import unittest
import os
import sys
from unittest.mock import patch, MagicMock

# 添加父目录到路径以导入模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from confidence_uncertainty_demo import (
    UncertaintySource, EscalationLevel, ConfidenceScore, ConfidenceAwareAgent
)


class TestEnums(unittest.TestCase):
    """测试枚举类"""

    def test_uncertainty_source_values(self):
        """测试不确定性来源枚举值"""
        self.assertEqual(UncertaintySource.DATA_QUALITY.value, "数据质量不足")
        self.assertEqual(UncertaintySource.AMBIGUOUS_INPUT.value, "输入歧义")
        self.assertEqual(UncertaintySource.KNOWLEDGE_GAP.value, "知识缺口")
        self.assertEqual(UncertaintySource.CONFLICTING_EVIDENCE.value, "证据冲突")
        self.assertEqual(UncertaintySource.OUT_OF_DISTRIBUTION.value, "超出训练范围")

    def test_escalation_level_values(self):
        """测试升级级别枚举值"""
        self.assertEqual(EscalationLevel.AUTO_HANDLE.value, "自动处理")
        self.assertEqual(EscalationLevel.HUMAN_REVIEW.value, "人工复核")
        self.assertEqual(EscalationLevel.HUMAN_TAKEOVER.value, "人工接管")


class TestConfidenceScore(unittest.TestCase):
    """测试 ConfidenceScore 类"""

    def test_initialization(self):
        """测试初始化"""
        score = ConfidenceScore(
            overall_confidence=0.85,
            data_confidence=0.9,
            reasoning_confidence=0.8,
            execution_confidence=0.85,
            uncertainty_sources=[UncertaintySource.DATA_QUALITY],
            explanation="测试解释"
        )

        self.assertEqual(score.overall_confidence, 0.85)
        self.assertEqual(score.data_confidence, 0.9)
        self.assertEqual(score.reasoning_confidence, 0.8)
        self.assertEqual(score.execution_confidence, 0.85)
        self.assertEqual(len(score.uncertainty_sources), 1)
        self.assertEqual(score.uncertainty_sources[0], UncertaintySource.DATA_QUALITY)
        self.assertEqual(score.explanation, "测试解释")

    def test_initialization_defaults(self):
        """测试默认初始化"""
        score = ConfidenceScore(
            overall_confidence=0.8,
            data_confidence=0.9,
            reasoning_confidence=0.7,
            execution_confidence=0.8
        )

        self.assertEqual(len(score.uncertainty_sources), 0)
        self.assertEqual(score.explanation, "")

    def test_get_escalation_level_auto_handle(self):
        """测试自动处理级别（需显式设置calibrated_confidence以绕过温度缩放）"""
        score = ConfidenceScore(
            overall_confidence=0.9,
            data_confidence=0.9,
            reasoning_confidence=0.9,
            execution_confidence=0.9,
            calibrated_confidence=0.9  # 显式设置，绕过温度缩放
        )
        self.assertEqual(score.get_escalation_level(), EscalationLevel.AUTO_HANDLE)

    def test_get_escalation_level_human_review(self):
        """测试人工复核级别"""
        score = ConfidenceScore(
            overall_confidence=0.7,
            data_confidence=0.7,
            reasoning_confidence=0.7,
            execution_confidence=0.7
        )
        self.assertEqual(score.get_escalation_level(), EscalationLevel.HUMAN_REVIEW)

    def test_get_escalation_level_human_takeover(self):
        """测试人工接管级别"""
        score = ConfidenceScore(
            overall_confidence=0.4,
            data_confidence=0.4,
            reasoning_confidence=0.4,
            execution_confidence=0.4
        )
        self.assertEqual(score.get_escalation_level(), EscalationLevel.HUMAN_TAKEOVER)

    def test_to_dict(self):
        """测试转换为字典"""
        score = ConfidenceScore(
            overall_confidence=0.85,
            data_confidence=0.9,
            reasoning_confidence=0.8,
            execution_confidence=0.85,
            uncertainty_sources=[UncertaintySource.DATA_QUALITY, UncertaintySource.KNOWLEDGE_GAP],
            explanation="综合评估结果"
        )

        result = score.to_dict()

        expected_keys = [
            "overall_confidence", "data_confidence", "reasoning_confidence",
            "execution_confidence", "uncertainty_sources", "explanation", "escalation_level"
        ]

        for key in expected_keys:
            self.assertIn(key, result)

        self.assertEqual(result["overall_confidence"], 0.85)
        # 校准后置信度约0.57（温度缩放T=1.5），预期为HUMAN_REVIEW
        self.assertEqual(result["escalation_level"], EscalationLevel.HUMAN_REVIEW.value)
        self.assertEqual(len(result["uncertainty_sources"]), 2)
        self.assertIn("数据质量不足", result["uncertainty_sources"])


class TestConfidenceAwareAgent(unittest.TestCase):
    """测试 ConfidenceAwareAgent 类"""

    def setUp(self):
        """测试前准备"""
        self.agent = ConfidenceAwareAgent("测试智能体", use_llm=False)

    def test_initialization(self):
        """测试初始化"""
        self.assertEqual(self.agent.name, "测试智能体")
        self.assertFalse(self.agent.use_llm)
        self.assertIsNone(self.agent.model_client)

    @patch('confidence_uncertainty_demo.validate_config')
    @patch('confidence_uncertainty_demo.EnvManager')
    @patch('confidence_uncertainty_demo.ModelClient')
    def test_initialization_with_llm_success(self, mock_model_client, mock_env_manager, mock_validate):
        """测试启用大模型成功初始化"""
        mock_validate.return_value = True
        
        mock_config = MagicMock()
        mock_config.api_key = "test_key"
        mock_config.base_url = "test_url"
        mock_config.model = "test_model"
        mock_env_manager.return_value.get_model_config.return_value = mock_config

        mock_client = MagicMock()
        mock_model_client.return_value = mock_client

        agent = ConfidenceAwareAgent("测试智能体", use_llm=True)

        self.assertTrue(agent.use_llm)
        self.assertIsNotNone(agent.model_client)

    @patch('confidence_uncertainty_demo.validate_config')
    def test_initialization_with_llm_failure(self, mock_validate):
        """测试启用大模型失败初始化"""
        mock_validate.side_effect = Exception("配置失败")

        with patch('builtins.print') as mock_print:
            agent = ConfidenceAwareAgent("测试智能体", use_llm=True)

            self.assertFalse(agent.use_llm)
            self.assertIsNone(agent.model_client)
            mock_print.assert_called()

    def test_evaluate_data_confidence_complete(self):
        """测试数据置信度评估 - 完整数据"""
        context = {
            "required_fields": ["name", "email", "phone"],
            "provided_data": {"name": "张三", "email": "zhangsan@example.com", "phone": "123456789"},
            "data_quality": 0.95
        }

        confidence = self.agent._evaluate_data_confidence(context)
        self.assertAlmostEqual(confidence, (1.0 * 0.6 + 0.95 * 0.4), places=2)

    def test_evaluate_data_confidence_incomplete(self):
        """测试数据置信度评估 - 不完整数据"""
        context = {
            "required_fields": ["name", "email", "phone"],
            "provided_data": {"name": "张三"},  # 缺少email和phone
            "data_quality": 0.8
        }

        confidence = self.agent._evaluate_data_confidence(context)
        expected = ((1/3) * 0.6 + 0.8 * 0.4)  # 1/3 ≈ 0.333
        self.assertAlmostEqual(confidence, expected, places=2)

    def test_evaluate_data_confidence_no_requirements(self):
        """测试数据置信度评估 - 无特殊要求"""
        context = {
            "provided_data": {"any": "data"},
            "data_quality": 0.9
        }

        confidence = self.agent._evaluate_data_confidence(context)
        self.assertEqual(confidence, 0.9)

    def test_evaluate_reasoning_confidence_known_task(self):
        """测试推理置信度评估 - 已知任务"""
        confidence = self.agent._evaluate_reasoning_confidence("数据分析任务", {})
        self.assertEqual(confidence, 0.9)

    def test_evaluate_reasoning_confidence_unknown_task(self):
        """测试推理置信度评估 - 未知任务"""
        confidence = self.agent._evaluate_reasoning_confidence("未知任务类型", {})
        self.assertEqual(confidence, 0.5)

    def test_evaluate_reasoning_confidence_ambiguous(self):
        """测试推理置信度评估 - 歧义输入"""
        context = {"is_ambiguous": True}
        confidence = self.agent._evaluate_reasoning_confidence("数据分析任务", context)
        self.assertEqual(confidence, 0.6)

    def test_evaluate_execution_confidence_known_task(self):
        """测试执行置信度评估 - 已知任务类型"""
        confidence = self.agent._evaluate_execution_confidence("数据分析报告")
        self.assertEqual(confidence, 0.95)  # "数据分析" in task

    def test_evaluate_execution_confidence_unknown_task(self):
        """测试执行置信度评估 - 未知任务类型"""
        confidence = self.agent._evaluate_execution_confidence("未知任务")
        self.assertEqual(confidence, 0.5)

    def test_evaluate_execution_confidence_low_confidence_task(self):
        """测试执行置信度评估 - 低置信度任务"""
        confidence = self.agent._evaluate_execution_confidence("图像处理任务")
        self.assertEqual(confidence, 0.3)

    def test_identify_uncertainty_sources_data_quality(self):
        """测试识别不确定性来源 - 数据质量"""
        sources = self.agent._identify_uncertainty_sources(0.6, 0.9, 0.9, {})
        self.assertIn(UncertaintySource.DATA_QUALITY, sources)

    def test_identify_uncertainty_sources_ambiguous_input(self):
        """测试识别不确定性来源 - 歧义输入"""
        context = {"is_ambiguous": True}
        sources = self.agent._identify_uncertainty_sources(0.9, 0.9, 0.9, context)
        self.assertIn(UncertaintySource.AMBIGUOUS_INPUT, sources)

    def test_identify_uncertainty_sources_knowledge_gap(self):
        """测试识别不确定性来源 - 知识缺口"""
        sources = self.agent._identify_uncertainty_sources(0.9, 0.5, 0.9, {})
        self.assertIn(UncertaintySource.KNOWLEDGE_GAP, sources)

    def test_identify_uncertainty_sources_conflicting_evidence(self):
        """测试识别不确定性来源 - 证据冲突"""
        context = {"has_conflicts": True}
        sources = self.agent._identify_uncertainty_sources(0.9, 0.9, 0.9, context)
        self.assertIn(UncertaintySource.CONFLICTING_EVIDENCE, sources)

    def test_identify_uncertainty_sources_out_of_distribution(self):
        """测试识别不确定性来源 - 超出训练范围"""
        sources = self.agent._identify_uncertainty_sources(0.9, 0.9, 0.4, {})
        self.assertIn(UncertaintySource.OUT_OF_DISTRIBUTION, sources)

    def test_generate_explanation_high_confidence(self):
        """测试生成解释 - 高置信度"""
        explanation = self.agent._generate_explanation(0.9, 0.9, 0.9, 0.9, [])
        self.assertIn("可以自动处理", explanation)

    def test_generate_explanation_medium_confidence(self):
        """测试生成解释 - 中等置信度"""
        explanation = self.agent._generate_explanation(0.7, 0.7, 0.7, 0.7, [])
        self.assertIn("建议人工复核结果", explanation)

    def test_generate_explanation_low_confidence(self):
        """测试生成解释 - 低置信度"""
        explanation = self.agent._generate_explanation(0.4, 0.4, 0.4, 0.4, [])
        self.assertIn("建议转人工处理", explanation)

    def test_generate_explanation_with_sources(self):
        """测试生成解释 - 包含不确定性来源"""
        sources = [UncertaintySource.DATA_QUALITY, UncertaintySource.KNOWLEDGE_GAP]
        explanation = self.agent._generate_explanation(0.8, 0.8, 0.8, 0.8, sources)
        self.assertIn("数据质量不足", explanation)
        self.assertIn("知识缺口", explanation)

    def test_generate_explanation_with_weakest_link(self):
        """测试生成解释 - 突出最薄弱环节"""
        explanation = self.agent._generate_explanation(0.8, 0.9, 0.6, 0.9, [])
        self.assertIn("推理环节", explanation)
        self.assertIn("0.60", explanation)

    @patch('builtins.print')
    def test_process_with_confidence(self, mock_print):
        """测试带置信度评估的任务处理"""
        task = "分析销售数据"
        context = {
            "required_fields": ["sales_data", "date_range"],
            "provided_data": {"sales_data": "data", "date_range": "2024-01"},
            "data_quality": 0.95,
            "is_ambiguous": False
        }

        result = self.agent.process_with_confidence(task, context)

        # 验证结果结构
        self.assertIn("task", result)
        self.assertIn("confidence_score", result)
        self.assertIn("escalation_level", result)
        self.assertIn("result", result)

        self.assertEqual(result["task"], task)

        # 使用校准后置信度（calibrated_confidence）判断预期级别
        conf_score = result["confidence_score"]
        calibrated_conf = conf_score.get("calibrated_confidence", conf_score["overall_confidence"])
        adjusted = calibrated_conf * conf_score.get("consistency_score", 1.0)
        if adjusted >= 0.8:
            expected_level = EscalationLevel.AUTO_HANDLE.value
        elif adjusted >= 0.5:
            expected_level = EscalationLevel.HUMAN_REVIEW.value
        else:
            expected_level = EscalationLevel.HUMAN_TAKEOVER.value

        self.assertEqual(result["escalation_level"], expected_level)

        # 验证置信度分数结构
        conf_score = result["confidence_score"]
        required_keys = [
            "overall_confidence", "data_confidence", "reasoning_confidence",
            "execution_confidence", "uncertainty_sources", "explanation", "escalation_level"
        ]
        for key in required_keys:
            self.assertIn(key, conf_score)

    @patch('confidence_uncertainty_demo.call_model')
    def test_execute_task_auto_handle(self, mock_call):
        """测试执行任务 - 自动处理 (真实调用)"""
        mock_call.return_value = "任务完成结果"
        result = self.agent._execute_task("测试任务", {}, EscalationLevel.AUTO_HANDLE)
        self.assertIn("执行结果", result)
        self.assertIn("任务完成结果", result)

    @patch('confidence_uncertainty_demo.call_model')
    def test_execute_task_human_review(self, mock_call):
        """测试执行任务 - 人工复核 (真实调用)"""
        mock_call.return_value = "任务完成结果"
        result = self.agent._execute_task("测试任务", {}, EscalationLevel.HUMAN_REVIEW)
        self.assertIn("需人工复核", result)
        self.assertIn("执行结果", result)

    def test_execute_task_human_takeover(self):
        """测试执行任务 - 人工接管 (直接拒绝)"""
        result = self.agent._execute_task("测试任务", {}, EscalationLevel.HUMAN_TAKEOVER)
        self.assertIn("系统拒绝执行", result)
        self.assertIn("转人工处理", result)


if __name__ == '__main__':
    unittest.main()