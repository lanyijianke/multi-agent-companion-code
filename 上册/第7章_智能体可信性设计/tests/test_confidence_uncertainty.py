#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 智能体可信性设计
置信度评估与不确定性管理的测试用例
"""

import unittest
import os
import sys
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import confidence_uncertainty_demo as confidence_demo
from confidence_uncertainty_demo import (
    UncertaintySource,
    EscalationLevel,
    ConfidenceScore,
    ConfidenceAwareAgent,
)


class TestEnums(unittest.TestCase):
    """测试枚举类"""

    def test_default_model_config_file_points_to_companion_code_root(self):
        """测试直接运行脚本时默认读取 companion_code/model_configs.json"""
        self.assertTrue(confidence_demo.DEFAULT_MODEL_CONFIG_FILE.endswith("companion_code/model_configs.json"))
        self.assertEqual(os.environ.get("MODEL_CONFIG_FILE"), confidence_demo.DEFAULT_MODEL_CONFIG_FILE)

    def test_uncertainty_source_values(self):
        self.assertEqual(UncertaintySource.DATA_QUALITY.value, "数据质量不足")
        self.assertEqual(UncertaintySource.AMBIGUOUS_INPUT.value, "输入歧义")
        self.assertEqual(UncertaintySource.KNOWLEDGE_GAP.value, "知识缺口")
        self.assertEqual(UncertaintySource.CONFLICTING_EVIDENCE.value, "证据冲突")
        self.assertEqual(UncertaintySource.OUT_OF_DISTRIBUTION.value, "超出训练范围")

    def test_escalation_level_values(self):
        self.assertEqual(EscalationLevel.AUTO_HANDLE.value, "自动处理")
        self.assertEqual(EscalationLevel.HUMAN_REVIEW.value, "人工复核")
        self.assertEqual(EscalationLevel.HUMAN_TAKEOVER.value, "人工接管")


class TestConfidenceScore(unittest.TestCase):
    """测试 ConfidenceScore 类"""

    def test_initialization(self):
        score = ConfidenceScore(
            overall_confidence=0.85,
            data_confidence=0.9,
            reasoning_confidence=0.8,
            execution_confidence=0.85,
            uncertainty_sources=[UncertaintySource.DATA_QUALITY],
            explanation="测试解释",
        )

        self.assertEqual(score.overall_confidence, 0.85)
        self.assertEqual(score.data_confidence, 0.9)
        self.assertEqual(score.reasoning_confidence, 0.8)
        self.assertEqual(score.execution_confidence, 0.85)
        self.assertEqual(score.uncertainty_sources[0], UncertaintySource.DATA_QUALITY)
        self.assertEqual(score.explanation, "测试解释")

    def test_get_escalation_level_auto_handle(self):
        score = ConfidenceScore(
            overall_confidence=0.9,
            data_confidence=0.9,
            reasoning_confidence=0.9,
            execution_confidence=0.9,
            calibrated_confidence=0.9,
            consistency_score=0.95,
        )
        self.assertEqual(score.get_escalation_level(), EscalationLevel.AUTO_HANDLE)

    def test_get_escalation_level_human_review(self):
        score = ConfidenceScore(
            overall_confidence=0.7,
            data_confidence=0.7,
            reasoning_confidence=0.7,
            execution_confidence=0.7,
        )
        self.assertEqual(score.get_escalation_level(), EscalationLevel.HUMAN_REVIEW)

    def test_get_escalation_level_human_takeover(self):
        score = ConfidenceScore(
            overall_confidence=0.4,
            data_confidence=0.4,
            reasoning_confidence=0.4,
            execution_confidence=0.4,
        )
        self.assertEqual(score.get_escalation_level(), EscalationLevel.HUMAN_TAKEOVER)

    def test_to_dict(self):
        score = ConfidenceScore(
            overall_confidence=0.85,
            data_confidence=0.9,
            reasoning_confidence=0.8,
            execution_confidence=0.85,
            uncertainty_sources=[UncertaintySource.DATA_QUALITY, UncertaintySource.KNOWLEDGE_GAP],
            explanation="综合评估结果",
        )

        result = score.to_dict()
        self.assertIn("overall_confidence", result)
        self.assertIn("calibrated_confidence", result)
        self.assertIn("consistency_score", result)
        self.assertIn("uncertainty_sources", result)
        self.assertEqual(result["overall_confidence"], 0.85)
        self.assertIn("数据质量不足", result["uncertainty_sources"])


class TestConfidenceAwareAgent(unittest.TestCase):
    """测试 ConfidenceAwareAgent 类"""

    @staticmethod
    def _mock_model_config():
        return {
            "api_key": "test_key",
            "base_url": "test_url",
            "model": "test_model",
        }

    @patch("confidence_uncertainty_demo.validate_config")
    def test_initialization_requires_real_llm(self, mock_validate):
        """测试未配置 LLM 时直接失败，不回退到本地模式"""
        mock_validate.return_value = False

        with self.assertRaises(RuntimeError):
            ConfidenceAwareAgent("测试智能体", use_llm=True)

    @patch("confidence_uncertainty_demo.create_client")
    @patch("confidence_uncertainty_demo.validate_config")
    def test_initialization_with_llm_success(self, mock_validate, mock_create_client):
        """测试启用大模型成功初始化"""
        mock_validate.return_value = True
        mock_create_client.return_value = MagicMock()

        agent = ConfidenceAwareAgent("测试智能体", use_llm=True)

        self.assertTrue(agent.use_llm)
        self.assertIsNotNone(agent.embedding_client)
        mock_validate.assert_called_with()

    @patch("confidence_uncertainty_demo.create_client")
    @patch("confidence_uncertainty_demo.validate_config")
    def test_self_reflect_critique_filters_no_issue_response(
        self, mock_validate, mock_create_client
    ):
        """测试反思批判会过滤“没有问题”类回复"""
        mock_validate.return_value = True
        mock_create_client.return_value = MagicMock()
        agent = ConfidenceAwareAgent("测试智能体", use_llm=True)
        initial_score = ConfidenceScore(0.8, 0.8, 0.8, 0.8, explanation="初始解释")

        with patch("confidence_uncertainty_demo.call_model", return_value="没有明显问题"):
            critique = agent._self_reflect_critique("分析任务", {}, initial_score)

        self.assertEqual(critique, "")

    @patch.object(ConfidenceAwareAgent, "_compute_explanation_similarity", return_value=0.9)
    def test_check_consistency_uses_multiple_llm_samples(self, mock_similarity):
        """测试一致性检查基于多次 LLM 样本计算"""
        agent = object.__new__(ConfidenceAwareAgent)
        agent.embedding_client = None
        samples = [
            ConfidenceScore(0.80, 0.8, 0.8, 0.8, explanation="解释一"),
            ConfidenceScore(0.82, 0.8, 0.8, 0.8, explanation="解释二"),
            ConfidenceScore(0.78, 0.8, 0.8, 0.8, explanation="解释三"),
        ]

        with patch.object(agent, "_llm_evaluate_confidence", side_effect=samples):
            score = agent._check_consistency("分析任务", {"data": "test"}, num_samples=3)

        self.assertGreater(score, 0.0)
        self.assertLessEqual(score, 1.0)
        mock_similarity.assert_called_once()

    @patch.object(ConfidenceAwareAgent, "_compute_explanation_similarity", return_value=0.92)
    @patch("confidence_uncertainty_demo.create_client")
    @patch("confidence_uncertainty_demo.validate_config")
    @patch("confidence_uncertainty_demo.call_model")
    def test_evaluate_confidence_uses_llm_pipeline(
        self,
        mock_call,
        mock_validate,
        mock_create_client,
        mock_similarity,
    ):
        """测试置信度评估完整走 LLM 流程"""
        mock_validate.return_value = True
        mock_create_client.return_value = MagicMock()
        mock_call.side_effect = [
            '{"data_confidence": 0.98, "reasoning_confidence": 0.90, "execution_confidence": 0.92, "overall_confidence": 0.94, "uncertainty_sources": [], "explanation": "基础解释"}',
            "日期范围略有歧义",
            '{"data_confidence": 0.98, "reasoning_confidence": 0.91, "execution_confidence": 0.92, "overall_confidence": 0.95, "uncertainty_sources": [], "explanation": "样本一"}',
            '{"data_confidence": 0.97, "reasoning_confidence": 0.89, "execution_confidence": 0.91, "overall_confidence": 0.93, "uncertainty_sources": [], "explanation": "样本二"}',
            '{"data_confidence": 0.98, "reasoning_confidence": 0.90, "execution_confidence": 0.92, "overall_confidence": 0.94, "uncertainty_sources": [], "explanation": "样本三"}',
        ]

        agent = ConfidenceAwareAgent("测试智能体", use_llm=True)
        score = agent.evaluate_confidence(
            "分析销售数据并生成月度报告",
            {
                "required_fields": ["sales_data", "date_range"],
                "provided_data": {"sales_data": "完整数据", "date_range": "2024-01"},
                "data_quality": 0.95,
            },
        )

        self.assertGreater(score.overall_confidence, 0.9)
        self.assertEqual(score.critique_findings, "日期范围略有歧义")
        self.assertGreater(score.consistency_score, 0.0)
        self.assertEqual(mock_call.call_count, 5)

    def test_execute_task_human_takeover(self):
        """测试人工接管时不继续调用模型执行"""
        agent = object.__new__(ConfidenceAwareAgent)
        agent.use_llm = True
        result = agent._execute_task("测试任务", {}, EscalationLevel.HUMAN_TAKEOVER)
        self.assertIn("系统拒绝执行", result)

    @patch("confidence_uncertainty_demo.call_model", return_value="任务完成结果")
    def test_execute_task_human_review_uses_llm(self, mock_call):
        """测试人工复核场景仍通过 LLM 执行任务"""
        agent = object.__new__(ConfidenceAwareAgent)
        agent.use_llm = True
        result = agent._execute_task("测试任务", {"data": "test"}, EscalationLevel.HUMAN_REVIEW)

        self.assertIn("需人工复核", result)
        self.assertIn("任务完成结果", result)
        mock_call.assert_called_once()

    @patch.object(ConfidenceAwareAgent, "evaluate_confidence")
    @patch("confidence_uncertainty_demo.call_model", return_value="执行成功")
    def test_process_with_confidence(self, mock_call, mock_evaluate):
        """测试带置信度评估的任务处理"""
        agent = object.__new__(ConfidenceAwareAgent)
        agent.name = "测试智能体"
        agent.use_llm = True

        score = ConfidenceScore(
            overall_confidence=0.9,
            data_confidence=0.9,
            reasoning_confidence=0.9,
            execution_confidence=0.9,
            explanation="整体可执行",
            calibrated_confidence=0.85,
            consistency_score=0.95,
        )
        mock_evaluate.return_value = score

        result = agent.process_with_confidence("分析销售数据", {"data": "test"})

        self.assertEqual(result["task"], "分析销售数据")
        self.assertEqual(result["escalation_level"], EscalationLevel.AUTO_HANDLE.value)
        self.assertIn("执行结果", result["result"])
        mock_call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
