#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单元测试基础演示 - 测试文件

测试 unit_testing_basics_demo.py 中的类和函数
"""

import unittest
import json
from unittest.mock import Mock, patch
import sys
import os

# 添加父目录到路径，以便导入demo模块
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unit_testing_basics_demo import (  # noqa: E402
    OrderQueryAgent,
    MockLLMClient,
    MockDatabaseClient,
    demonstrate_mock_patterns,
    run_unit_tests,
)


class TestOrderQueryAgentExternal(unittest.TestCase):
    """外部测试 OrderQueryAgent 类"""

    def setUp(self):
        """测试前准备"""
        self.mock_llm = MockLLMClient()
        self.mock_db = MockDatabaseClient()
        self.agent = OrderQueryAgent(
            llm_client=self.mock_llm, database_client=self.mock_db
        )

    def test_agent_initialization(self):
        """测试智能体初始化"""
        agent = OrderQueryAgent()
        self.assertIsInstance(agent.llm_client, MockLLMClient)
        self.assertIsInstance(agent.database_client, MockDatabaseClient)

    def test_agent_with_custom_clients(self):
        """测试使用自定义客户端的智能体"""
        custom_llm = Mock()
        custom_db = Mock()
        agent = OrderQueryAgent(llm_client=custom_llm, database_client=custom_db)

        self.assertEqual(agent.llm_client, custom_llm)
        self.assertEqual(agent.database_client, custom_db)

    def test_process_with_real_mock_clients(self):
        """测试使用真实的Mock客户端处理请求"""
        # Mock大模型Client 会识别包含数字的查询
        result = self.agent.process("查询订单12345的状态")

        self.assertIn("intent", result)
        self.assertIn("order_id", result)
        self.assertIn("status", result)
        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(result["status"], "已发货")

    def test_process_unknown_intent(self):
        """测试未知意图处理"""
        result = self.agent.process("今天天气怎么样")

        self.assertIn("error", result)
        self.assertIn("无法识别查询意图", result["error"])

    def test_process_missing_order_id(self):
        """测试缺少订单号的情况"""
        result = self.agent.process("查询我的订单")

        self.assertIn("error", result)
        self.assertIn("无法识别查询意图", result["error"])


class TestMockLLMClient(unittest.TestCase):
    """测试 Mock大模型Client 类"""

    def setUp(self):
        self.client = MockLLMClient()

    def test_initial_state(self):
        """测试初始状态"""
        self.assertEqual(self.client.call_count, 0)

    def test_analyze_intent_order_query(self):
        """测试订单查询意图识别"""
        result = self.client.analyze_intent("查询订单12345的状态")

        self.assertEqual(result["intent"], "query_order")
        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(self.client.call_count, 1)

    def test_analyze_intent_return_request(self):
        """测试退货申请意图识别"""
        result = self.client.analyze_intent("订单12345质量问题要退货")

        self.assertEqual(result["intent"], "unknown")  # Mock逻辑简单，只识别"查询订单"
        # 不包含订单号，因为Mock逻辑只在"查询订单"时提取

    def test_analyze_intent_unknown(self):
        """测试未知意图"""
        result = self.client.analyze_intent("今天天气真好")

        self.assertEqual(result["intent"], "unknown")
        self.assertNotIn("order_id", result)

    def test_call_count_increment(self):
        """测试调用计数器"""
        initial_count = self.client.call_count

        self.client.analyze_intent("test1")
        self.assertEqual(self.client.call_count, initial_count + 1)

        self.client.analyze_intent("test2")
        self.assertEqual(self.client.call_count, initial_count + 2)


class TestMockDatabaseClient(unittest.TestCase):
    """测试 MockDatabaseClient 类"""

    def setUp(self):
        self.client = MockDatabaseClient()

    def test_query_existing_order(self):
        """测试查询存在的订单"""
        result = self.client.query_order("12345")

        self.assertIsNotNone(result)
        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(result["status"], "已发货")
        self.assertEqual(result["tracking_number"], "SF1234567890")

    def test_query_pending_order(self):
        """测试查询待发货订单"""
        result = self.client.query_order("67890")

        self.assertIsNotNone(result)
        self.assertEqual(result["order_id"], "67890")
        self.assertEqual(result["status"], "待发货")
        self.assertIsNone(result["tracking_number"])

    def test_query_nonexistent_order(self):
        """测试查询不存在的订单"""
        result = self.client.query_order("99999")

        self.assertIsNone(result)

    def test_data_integrity(self):
        """测试数据完整性"""
        # 确保多次查询返回相同结果
        result1 = self.client.query_order("12345")
        result2 = self.client.query_order("12345")

        self.assertEqual(result1, result2)


class TestDemonstrateMockPatterns(unittest.TestCase):
    """测试 demonstrate_mock_patterns 函数"""

    def test_function_runs_without_error(self):
        """测试函数能正常运行"""
        try:
            demonstrate_mock_patterns()
        except Exception as e:
            self.fail(f"demonstrate_mock_patterns() 抛出了未预期的异常: {e}")

    @patch("builtins.print")
    def test_function_output(self, mock_print):
        """测试函数输出"""
        demonstrate_mock_patterns()

        # 验证至少调用了一次print（在异常抛出前）
        self.assertTrue(mock_print.called)
        self.assertGreater(mock_print.call_count, 0)


class TestRunUnitTests(unittest.TestCase):
    """测试 run_unit_tests 函数"""

    @patch("unittest.TestLoader")
    @patch("unittest.TextTestRunner")
    @patch("unittest.TestSuite")
    def test_function_runs_without_error(
        self, mock_suite_class, mock_runner_class, mock_loader_class
    ):
        """测试函数能正常运行"""
        # 配置Mock
        mock_loader = Mock()
        mock_loader.loadTestsFromTestCase.return_value = [Mock()]  # 返回可迭代对象
        mock_loader_class.return_value = mock_loader

        mock_suite_instance = Mock()
        mock_suite_class.return_value = mock_suite_instance
        mock_suite_instance.addTests = Mock()

        mock_runner = Mock()
        mock_result = Mock()
        mock_result.testsRun = 5
        mock_result.failures = []
        mock_result.errors = []
        mock_runner.run.return_value = mock_result
        mock_runner_class.return_value = mock_runner

        try:
            run_unit_tests()
        except Exception as e:
            self.fail(f"run_unit_tests() 抛出异常: {e}")

    @patch("builtins.print")
    def test_success_message_printed(self, mock_print):
        """测试成功消息输出"""
        with patch("unittest.TestLoader"), patch(
            "unittest.TextTestRunner"
        ) as mock_runner_class, patch("unittest.TestSuite"):

            mock_runner = Mock()
            mock_result = Mock()
            mock_result.testsRun = 3
            mock_result.failures = []
            mock_result.errors = []
            mock_runner.run.return_value = mock_result
            mock_runner_class.return_value = mock_runner

            run_unit_tests()

            # 检查是否打印了成功消息
            success_found = any(
                "所有测试通过" in str(call) for call in mock_print.call_args_list
            )
            self.assertTrue(success_found, "应该打印成功消息")


class TestSnapshotFunctionality(unittest.TestCase):
    """测试快照功能"""

    def test_snapshot_with_mock(self):
        """测试快照测试的Mock版本"""
        from unit_testing_basics_demo import OrderQueryAgent

        agent = OrderQueryAgent()
        response = agent.process("查询订单12345的状态")

        # 验证响应结构
        self.assertIn("intent", response)
        self.assertIn("order_id", response)
        self.assertIn("status", response)
        self.assertIn("response_text", response)

        # 验证可以序列化为JSON
        json_str = json.dumps(response, ensure_ascii=False, indent=2)
        self.assertIsInstance(json_str, str)
        self.assertGreater(len(json_str), 0)


if __name__ == "__main__":
    # 运行测试
    unittest.main(verbosity=2)
