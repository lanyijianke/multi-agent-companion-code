#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端测试场景演示 - 测试文件

测试 end_to_end_testing_scenarios.py 中的类和函数。
重点验证跨智能体协作机制是否正确工作。
"""

import unittest
import os
import sys

# 添加 companion_code 到 Python 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_dir = os.path.abspath(os.path.join(script_dir, "../../"))
if companion_code_dir not in sys.path:
    sys.path.insert(0, companion_code_dir)

# 系统类从独立模块导入
from 下册.第7章_测试与质量保障.customer_service_system import (  # noqa: E402
    CustomerServiceSystem,
    OrderManagementAgent,
    ReturnManagementAgent,
    ComplaintHandlingAgent,
    MockDatabase,
    MockApprovalSystem,
)

# E2E 测试数据和 demo 从端到端模块导入
from 下册.第7章_测试与质量保障.end_to_end_testing_scenarios import (  # noqa: E402
    EndToEndTestData,
    demonstrate_e2e_scenarios,
)


class TestMockDatabase(unittest.TestCase):
    """测试 MockDatabase"""

    def setUp(self):
        self.db = MockDatabase()

    def test_get_existing_order(self):
        order = self.db.get_order("12345")
        self.assertIsNotNone(order)
        self.assertEqual(order["status"], "已发货")

    def test_get_nonexistent_order(self):
        self.assertIsNone(self.db.get_order("99999"))

    def test_save_complaint(self):
        initial_count = len(self.db.complaints)
        self.db.save_complaint({"id": "C1", "user_id": "u1"})
        self.assertEqual(len(self.db.complaints), initial_count + 1)


class TestMockApprovalSystem(unittest.TestCase):
    """测试 MockApprovalSystem"""

    def test_submit_return_request(self):
        system = MockApprovalSystem()
        result = system.submit_return_request(
            {"order_id": "12345", "user_id": "user001"}
        )
        self.assertIn("RET", result["request_id"])
        self.assertEqual(result["status"], "pending")


class TestOrderManagementAgent(unittest.TestCase):
    """测试订单管理智能体"""

    def setUp(self):
        self.db = MockDatabase()
        self.agent = OrderManagementAgent(config={}, database=self.db)

    def test_handle_peer_query_get_order_info(self):
        result = self.agent.handle_peer_query("get_order_info", {"order_id": "12345"})
        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(result["status"], "已发货")
        self.assertEqual(result["user_id"], "user001")

    def test_handle_peer_query_get_user_orders(self):
        result = self.agent.handle_peer_query("get_user_orders", {"user_id": "user001"})
        self.assertEqual(len(result["orders"]), 2)
        order_ids = [o["order_id"] for o in result["orders"]]
        self.assertIn("12345", order_ids)
        self.assertIn("11111", order_ids)

    def test_handle_peer_query_nonexistent_order(self):
        result = self.agent.handle_peer_query("get_order_info", {"order_id": "99999"})
        self.assertIn("error", result)

    def test_handle_peer_query_invalid_type(self):
        result = self.agent.handle_peer_query("bad_type", {})
        self.assertIn("error", result)

    def test_process_valid_order(self):
        result = self.agent.process("查询订单12345", user_id="user001")
        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(result["status"], "已发货")

    def test_process_nonexistent_order(self):
        result = self.agent.process("查询订单99999", user_id="user001")
        self.assertIn("error", result)

    def test_process_unauthorized(self):
        result = self.agent.process("查询订单12345", user_id="user002")
        self.assertIn("error", result)


class TestReturnManagementAgent(unittest.TestCase):
    """测试退货管理智能体——跨智能体协作"""

    def setUp(self):
        self.db = MockDatabase()
        self.order_agent = OrderManagementAgent(config={}, database=self.db)
        self.return_agent = ReturnManagementAgent(
            config={}, database=self.db, approval_system=MockApprovalSystem()
        )
        self.return_agent.register_peer("order", self.order_agent)

    def test_cross_agent_success(self):
        """订单 12345（已发货，属于 user001）——应成功退货"""
        result = self.return_agent.process("订单12345要退货", user_id="user001")

        self.assertIn("request_id", result, f"应有 request_id，实际: {result}")
        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["queried_agent"], "order")
        self.assertEqual(result["collaboration"]["query_type"], "get_order_info")
        self.assertEqual(result["collaboration"]["query_result"]["status"], "已发货")

    def test_cross_agent_status_rejected(self):
        """订单 67890（待发货）——应拒绝退货"""
        result = self.return_agent.process("订单67890要退货", user_id="user002")

        self.assertIn("error", result)
        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["query_result"]["status"], "待发货")

    def test_cross_agent_permission_rejected(self):
        """订单 12345 属于 user001，user002 试图退货——应拒绝"""
        result = self.return_agent.process("订单12345要退货", user_id="user002")

        self.assertIn("error", result)
        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["query_result"]["user_id"], "user001")

    def test_cross_agent_nonexistent_order(self):
        """订单 99999 不存在——应返回错误"""
        result = self.return_agent.process("订单99999要退货", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("collaboration", result)

    def test_no_peer_agent(self):
        """没有注册 peer 时，应返回服务不可用错误"""
        agent = ReturnManagementAgent(
            config={}, database=self.db, approval_system=MockApprovalSystem()
        )
        result = agent.process("订单12345要退货", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("不可用", result["error"])
        self.assertNotIn("collaboration", result)


class TestComplaintHandlingAgent(unittest.TestCase):
    """测试投诉处理智能体——跨智能体协作"""

    def setUp(self):
        self.db = MockDatabase()
        self.order_agent = OrderManagementAgent(config={}, database=self.db)
        self.complaint_agent = ComplaintHandlingAgent(config={}, database=self.db)
        self.complaint_agent.register_peer("order", self.order_agent)

    def test_cross_agent_with_order_history(self):
        """user001 有 2 个订单——投诉回复应附带订单信息"""
        result = self.complaint_agent.process(
            "商品质量太差，我要投诉", user_id="user001"
        )

        self.assertIn("complaint_id", result)
        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["query_type"], "get_user_orders")
        self.assertEqual(result["collaboration"]["orders_found"], 2)
        # 回复中应提到关联的订单
        self.assertIn("12345", result["message"])
        self.assertIn("11111", result["message"])

    def test_cross_agent_no_order_history(self):
        """user999 没有订单——仍然正常记录投诉"""
        result = self.complaint_agent.process("服务不好，我要投诉", user_id="user999")

        self.assertIn("complaint_id", result)
        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["orders_found"], 0)

    def test_complaint_saved_to_database(self):
        """投诉应被保存到数据库"""
        initial_count = len(self.db.complaints)
        self.complaint_agent.process("投诉内容", user_id="user001")
        self.assertEqual(len(self.db.complaints), initial_count + 1)
        saved = self.db.complaints[-1]
        self.assertEqual(saved["user_id"], "user001")
        self.assertEqual(saved["related_orders"], ["12345", "11111"])

    def test_no_peer_agent(self):
        """没有注册 peer 时，应返回服务不可用错误"""
        agent = ComplaintHandlingAgent(config={}, database=self.db)
        result = agent.process("我要投诉", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("不可用", result["error"])


class TestCustomerServiceSystem(unittest.TestCase):
    """测试完整系统"""

    def setUp(self):
        self.system = CustomerServiceSystem()

    def test_all_components_initialized(self):
        self.assertIn("reception", self.system.components)
        self.assertIn("order", self.system.components)
        self.assertIn("return", self.system.components)
        self.assertIn("complaint", self.system.components)

    def test_shared_database(self):
        """所有使用数据库的智能体应共享同一个实例"""
        order_db = self.system.components["order"].database
        return_db = self.system.components["return"].database
        complaint_db = self.system.components["complaint"].database
        self.assertIs(order_db, return_db)
        self.assertIs(order_db, complaint_db)

    def test_peer_registration(self):
        """退货和投诉智能体应已注册订单智能体为 peer"""
        self.assertIn("order", self.system.components["return"].peers)
        self.assertIn("order", self.system.components["complaint"].peers)


class TestEndToEndTestData(unittest.TestCase):
    """测试测试数据"""

    def setUp(self):
        self.test_data = EndToEndTestData()

    def test_all_scenarios_have_collaboration(self):
        """每个测试场景都应该验证 collaboration 字段"""
        for scenario in self.test_data.test_scenarios:
            self.assertIn(
                "collaboration",
                scenario["expected"],
                f"场景 '{scenario['name']}' 缺少 collaboration 断言",
            )

    def test_scenario_structure(self):
        for scenario in self.test_data.test_scenarios:
            self.assertIn("name", scenario)
            self.assertIn("user_id", scenario)
            self.assertIn("input", scenario)
            self.assertIn("expected", scenario)
            self.assertIn("contains", scenario["expected"])
            self.assertIn("collaboration", scenario["expected"])


class TestDemonstrateAndRun(unittest.TestCase):
    """测试演示函数能正常运行"""

    def test_demonstrate_runs(self):
        try:
            demonstrate_e2e_scenarios()
        except Exception as e:
            self.fail(f"demonstrate_e2e_scenarios() 抛出异常: {e}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
