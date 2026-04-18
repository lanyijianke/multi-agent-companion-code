#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 测试与质量保障 - 01_单元测试基础演示

【教学定位】
本示例是多智能体测试系列的"基础篇"，聚焦于单元测试的核心技术。
虽然示例使用单个智能体（OrderQueryAgent）演示，但这里教授的 Mock/依赖注入/
确定性测试等技术是后续多智能体协作测试的基石。

【⚠️ 重要：Mock测试的适用边界】
本示例使用 Mock 隔离大模型，这种方法适用于：
  ✅ 业务逻辑测试：路由、解析、状态机、工具调用等确定性逻辑
  ✅ 异常处理测试：验证错误分支的处理是否正确
  ✅ 快速回归测试：CI/CD中需要快速执行的测试

但Mock测试 **不适用于**：
  ❌ Prompt有效性测试：验证Prompt能否让大模型产生正确输出
  ❌ 模型输出质量测试：评估回答的准确性、相关性、是否有幻觉

👉 **Prompt有效性测试请参考：**
   - promptfoo_demo/   - 使用Promptfoo进行Prompt测试、质量评估和红队测试

【与后续示例的关系】
1. 本示例：掌握 Mock 隔离依赖、固定随机种子、时间模拟等基础技术
2. promptfoo_demo/：使用Promptfoo进行Prompt测试和质量评估
3. end_to_end_testing_scenarios.py：多智能体协作与端到端测试

【本示例核心内容】
1. 智能体单元测试设计（使用依赖注入实现可测试性）
2. Mock 外部依赖（隔离大模型、数据库等不确定因素）
3. 断言与调用验证（验证智能体行为的正确性）

"""

import unittest
from unittest.mock import Mock
from typing import Dict, Any, Optional


class OrderQueryAgent:
    """订单查询智能体示例"""

    def __init__(self, llm_client=None, database_client=None):
        self.llm_client = llm_client or MockLLMClient()
        self.database_client = database_client or MockDatabaseClient()

    def process(self, user_input: str) -> Dict[str, Any]:
        """处理用户查询请求"""
        # 1. 意图识别 (去黑盒化：此处应能显式看到 Prompt 构造)
        # 实际开发中，这一步会涉及 prompt = "分析意图: " + user_input
        intent_result = self.llm_client.analyze_intent(user_input)

        if intent_result.get("intent") != "query_order":
            return {"error": "无法识别查询意图"}

        # 2. 参数提取
        order_id = intent_result.get("order_id")
        if not order_id:
            return {"error": "未找到订单号，请提供订单ID"}

        # 3. 数据库查询
        order_info = self.database_client.query_order(order_id)
        if not order_info:
            return {"error": f"未找到订单 {order_id}"}

        # 4. 结果格式化
        return {
            "intent": "query_order",
            "order_id": order_id,
            "status": order_info.get("status"),
            "tracking_number": order_info.get("tracking_number"),
            "response_text": (
                f"订单{order_id}当前状态：{order_info.get('status')}，"
                f"物流单号：{order_info.get('tracking_number')}"
            ),
        }


class MockLLMClient:
    """模拟大模型客户端"""

    def __init__(self):
        self.call_count = 0

    def analyze_intent(self, text: str) -> Dict[str, Any]:
        """模拟意图分析"""
        self.call_count += 1

        # 简单的规则-based模拟
        if "查询订单" in text and any(char.isdigit() for char in text):
            # 提取订单号（简单实现）
            order_id = "".join([c for c in text if c.isdigit()])
            return {"intent": "query_order", "order_id": order_id}

        return {"intent": "unknown"}


class MockDatabaseClient:
    """模拟数据库客户端"""

    def __init__(self):
        self.test_data = {
            "12345": {
                "order_id": "12345",
                "status": "已发货",
                "tracking_number": "SF1234567890",
            },
            "67890": {"order_id": "67890", "status": "待发货", "tracking_number": None},
        }

    def query_order(self, order_id: str) -> Optional[Dict[str, Any]]:
        """模拟数据库查询"""
        return self.test_data.get(order_id)


class TestOrderQueryAgent(unittest.TestCase):
    """订单查询智能体的单元测试"""

    def setUp(self):
        """测试前准备"""
        # 创建Mock对象
        self.mock_llm = Mock()
        self.mock_db = Mock()

        # 创建智能体实例
        self.agent = OrderQueryAgent(
            llm_client=self.mock_llm, database_client=self.mock_db
        )

    def test_successful_order_query(self):
        """测试成功的订单查询"""
        # 配置Mock行为
        self.mock_llm.analyze_intent.return_value = {
            "intent": "query_order",
            "order_id": "12345",
        }

        self.mock_db.query_order.return_value = {
            "order_id": "12345",
            "status": "已发货",
            "tracking_number": "SF1234567890",
        }

        # 执行测试
        result = self.agent.process("查询订单12345的状态")

        # 断言结果
        self.assertEqual(result["intent"], "query_order")
        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(result["status"], "已发货")
        self.assertIn("订单12345", result["response_text"])
        self.assertIn("已发货", result["response_text"])

        # 验证Mock调用
        self.mock_llm.analyze_intent.assert_called_once_with("查询订单12345的状态")
        self.mock_db.query_order.assert_called_once_with("12345")

    def test_order_not_found(self):
        """测试订单不存在的情况"""
        self.mock_llm.analyze_intent.return_value = {
            "intent": "query_order",
            "order_id": "99999",
        }
        self.mock_db.query_order.return_value = None

        result = self.agent.process("查询订单99999")

        self.assertIn("error", result)
        self.assertIn("未找到订单", result["error"])

    def test_missing_order_id(self):
        """测试缺少订单号的情况"""
        self.mock_llm.analyze_intent.return_value = {
            "intent": "query_order"
            # 缺少order_id字段
        }

        result = self.agent.process("查询我的订单")

        self.assertIn("error", result)
        self.assertIn("未找到订单号", result["error"])

    def test_unrecognized_intent(self):
        """测试无法识别意图的情况"""
        self.mock_llm.analyze_intent.return_value = {"intent": "unknown"}

        result = self.agent.process("今天天气怎么样")

        self.assertIn("error", result)
        self.assertIn("无法识别查询意图", result["error"])


def demonstrate_mock_patterns():
    """演示不同的Mock模式"""
    print("=== Mock模式演示 ===")

    # 1. Mock返回值
    mock_llm = Mock()
    mock_llm.generate_response.return_value = "Mock响应"

    print(f"Mock返回值: {mock_llm.generate_response()}")

    # 2. Mock异常
    mock_llm.generate_response.side_effect = Exception("API超时")
    try:
        mock_llm.generate_response()
    except Exception as e:
        print(f"Mock异常: {e}")

    # 3. Mock调用历史
    mock_llm.reset_mock()  # 重置mock
    mock_llm.generate_response.side_effect = None  # 清除side_effect
    mock_llm.generate_response.return_value = "Mock响应"  # 重新设置返回值
    mock_llm.generate_response("输入1")
    mock_llm.generate_response("输入2")

    print(f"调用次数: {mock_llm.generate_response.call_count}")
    print(f"最后调用参数: {mock_llm.generate_response.call_args}")


def run_unit_tests():
    """运行所有单元测试"""
    print("=== 运行单元测试 ===")

    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestOrderQueryAgent))

    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print(f"\n测试结果: 运行 {result.testsRun} 个测试")
    if result.failures:
        print(f"失败: {len(result.failures)} 个")
    if result.errors:
        print(f"错误: {len(result.errors)} 个")
    if not result.failures and not result.errors:
        print("✅ 所有测试通过!")


if __name__ == "__main__":
    print("多智能体系统单元测试基础演示")
    print("=" * 50)

    # 演示Mock模式
    demonstrate_mock_patterns()

    # 运行单元测试
    run_unit_tests()

    print("\n" + "=" * 50)
    print("演示完成！")
    print("\n📚 关键要点:")
    print("1. 使用Mock隔离外部依赖，确保测试可控")
    print("2. 完善的断言验证功能正确性")

    print("\n⚠️  重要提示:")
    print("Mock测试适用于业务逻辑，但无法验证Prompt有效性！")

    print("\n🚀 后续学习路径:")
    print("  业务逻辑测试完成后，请继续学习：")
    print("  → promptfoo_demo/       # Prompt测试、质量评估和红队安全测试")
    print("  → end_to_end_testing_scenarios.py  # 多智能体协作与端到端测试")
