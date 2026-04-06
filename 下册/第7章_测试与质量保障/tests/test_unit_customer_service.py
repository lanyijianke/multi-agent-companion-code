#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 测试与质量保障 - 客服系统单元测试

单元测试聚焦于单个智能体的确定性逻辑，使用 Mock LLM，毫秒级完成。
与集成测试的区别：单元测试 Mock 掉所有外部依赖（包括其他智能体），
只验证被测智能体自身的业务逻辑。

本文件测试客服系统中各智能体的独立逻辑：
- OrderManagementAgent：handle_peer_query 的结构化数据返回
- ReturnManagementAgent：业务规则判断（状态校验、权限校验）
- ComplaintHandlingAgent：跨智能体查询的协作字段
- CustomerServiceSystem：系统组装正确性
"""

import unittest
from unittest.mock import Mock
import json
import os
import sys

# 添加 companion_code 到 Python 路径
script_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_dir = os.path.abspath(os.path.join(script_dir, "../../"))
sys.path.insert(0, companion_code_dir)

from 下册.第7章_测试与质量保障.customer_service_system import (  # noqa: E402
    MockDatabase,
    MockApprovalSystem,
    OrderManagementAgent,
    ReturnManagementAgent,
    CustomerServiceSystem,
)

# =============================================================================
# OrderManagementAgent 单元测试
# =============================================================================


class TestOrderManagementAgentPeerQuery(unittest.TestCase):
    """测试订单智能体的对等查询接口。

    handle_peer_query 是智能体间通信的"内部 API"，返回纯结构化数据，
    不经过 LLM，完全确定性。这是最基础也最重要的单元测试目标。
    """

    def setUp(self):
        self.db = MockDatabase()
        self.agent = OrderManagementAgent(
            config={}, database=self.db, llm_client=Mock()
        )

    def test_get_order_info_existing_order(self):
        """查询存在的订单，应返回完整的结构化数据"""
        result = self.agent.handle_peer_query("get_order_info", {"order_id": "12345"})

        self.assertEqual(result["order_id"], "12345")
        self.assertEqual(result["status"], "已发货")
        self.assertEqual(result["user_id"], "user001")
        self.assertEqual(result["tracking_number"], "SF1234567890")
        # 不应包含 error 字段
        self.assertNotIn("error", result)

    def test_get_order_info_nonexistent_order(self):
        """查询不存在的订单，应返回明确的错误信息"""
        result = self.agent.handle_peer_query("get_order_info", {"order_id": "99999"})

        self.assertIn("error", result)
        self.assertIn("99999", result["error"])

    def test_get_user_orders(self):
        """查询用户的所有订单，应返回该用户的订单列表"""
        result = self.agent.handle_peer_query("get_user_orders", {"user_id": "user001"})

        orders = result["orders"]
        self.assertEqual(len(orders), 2)
        order_ids = [o["order_id"] for o in orders]
        self.assertIn("12345", order_ids)
        self.assertIn("11111", order_ids)

    def test_get_user_orders_empty(self):
        """查询没有订单的用户，应返回空列表"""
        result = self.agent.handle_peer_query("get_user_orders", {"user_id": "user999"})

        self.assertEqual(result["orders"], [])

    def test_unsupported_query_type(self):
        """不支持的查询类型，应返回明确的错误信息"""
        result = self.agent.handle_peer_query("delete_order", {"order_id": "12345"})

        self.assertIn("error", result)
        self.assertIn("不支持", result["error"])


class TestOrderManagementAgentProcess(unittest.TestCase):
    """测试订单智能体面向用户的 process 方法。

    process 方法会调用 LLM 生成自然语言回复，
    单元测试中 Mock 掉 LLM，只验证业务逻辑部分。
    """

    def setUp(self):
        self.db = MockDatabase()
        self.mock_llm = Mock()

    def test_process_missing_order_id(self):
        """用户输入不含订单号，应返回明确的错误提示"""
        agent = OrderManagementAgent(
            config={}, database=self.db, llm_client=self.mock_llm
        )
        result = agent.process("查一下我的订单", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("请提供订单号", result["error"])

    def test_process_nonexistent_order(self):
        """查询不存在的订单，应返回明确的错误提示"""
        agent = OrderManagementAgent(
            config={}, database=self.db, llm_client=self.mock_llm
        )
        result = agent.process("查询订单99999", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("未找到订单", result["error"])

    def test_process_unauthorized_user(self):
        """查询别人的订单，应返回权限错误"""
        agent = OrderManagementAgent(
            config={}, database=self.db, llm_client=self.mock_llm
        )
        # user002 查询 user001 的订单 12345
        result = agent.process("查询订单12345", user_id="user002")

        self.assertIn("error", result)
        self.assertIn("无权", result["error"])


# =============================================================================
# ReturnManagementAgent 单元测试
# =============================================================================


class TestReturnManagementAgent(unittest.TestCase):
    """测试退货智能体的业务规则判断。

    退货智能体的核心逻辑是"程序化"的：先通过跨智能体查询获取订单信息，
    然后用代码（不是 LLM）判断是否允许退货。这部分逻辑完全确定性，
    是单元测试的重点。
    """

    def setUp(self):
        self.db = MockDatabase()
        self.approval = MockApprovalSystem()
        self.mock_llm = Mock()
        self.mock_peer = Mock()
        self.agent = ReturnManagementAgent(
            config={},
            database=self.db,
            approval_system=self.approval,
            llm_client=self.mock_llm,
        )
        self.agent.register_peer("order", self.mock_peer)

    def test_return_success_shipped_order(self):
        """已发货订单应允许退货"""
        # Mock 订单智能体返回"已发货"
        self.mock_peer.handle_peer_query.return_value = {
            "order_id": "12345",
            "status": "已发货",
            "user_id": "user001",
        }

        self.mock_llm.call_model.return_value = json.dumps(
            {
                "order_id": "12345",
                "request_id": "RET1000",
                "status": "已通过",
                "message": "退货申请已通过。",
            },
            ensure_ascii=False,
        )

        result = self.agent.process("订单12345要退货", user_id="user001")

        self.assertNotIn("error", result)
        self.assertIn("collaboration", result)

    def test_return_rejected_pending_status(self):
        """待发货订单应被拒绝退货"""
        self.mock_peer.handle_peer_query.return_value = {
            "order_id": "67890",
            "status": "待发货",
            "user_id": "user002",
        }

        result = self.agent.process("订单67890要退货", user_id="user002")

        self.assertIn("error", result)
        self.assertIn("不支持退货", result["error"])
        # collaboration 字段仍应存在，记录了跨智能体查询确实发生了
        self.assertIn("collaboration", result)

    def test_return_rejected_wrong_user(self):
        """只能申请自己订单的退货"""
        self.mock_peer.handle_peer_query.return_value = {
            "order_id": "12345",
            "status": "已发货",
            "user_id": "user001",  # 订单属于 user001
        }

        result = self.agent.process("订单12345要退货", user_id="user002")

        self.assertIn("error", result)
        self.assertIn("自己", result["error"])

    def test_return_rejected_nonexistent_order(self):
        """不存在的订单应返回错误"""
        self.mock_peer.handle_peer_query.return_value = {"error": "订单 99999 不存在"}

        result = self.agent.process("订单99999要退货", user_id="user001")

        self.assertIn("error", result)

    def test_peer_query_called_with_correct_params(self):
        """验证跨智能体查询使用了正确的参数"""
        self.mock_peer.handle_peer_query.return_value = {
            "order_id": "12345",
            "status": "已发货",
            "user_id": "user001",
        }
        self.mock_llm.call_model.return_value = json.dumps(
            {
                "order_id": "12345",
                "request_id": "RET1001",
                "status": "已通过",
                "message": "退货申请已通过。",
            },
            ensure_ascii=False,
        )

        self.agent.process("订单12345要退货", user_id="user001")

        # 验证跨智能体查询的调用参数
        self.mock_peer.handle_peer_query.assert_called_once_with(
            "get_order_info", {"order_id": "12345"}
        )


# =============================================================================
# CustomerServiceSystem 组装测试
# =============================================================================


class TestCustomerServiceSystemAssembly(unittest.TestCase):
    """测试系统组装的正确性。

    系统组装看似简单，但容易出错：如果忘记注册 peer 或使用了不同的
    数据库实例，跨智能体协作就会失败。这类问题只有在集成测试中才能发现。
    """

    def test_all_components_initialized(self):
        """所有智能体组件都应被正确创建"""
        system = CustomerServiceSystem()

        self.assertIn("reception", system.components)
        self.assertIn("order", system.components)
        self.assertIn("return", system.components)
        self.assertIn("complaint", system.components)

    def test_shared_database_instance(self):
        """所有子智能体应共享同一个数据库实例"""
        system = CustomerServiceSystem()

        db = system.components["order"].database
        self.assertIs(system.components["return"].database, db)
        self.assertIs(system.components["complaint"].database, db)

    def test_peer_registration(self):
        """退货和投诉智能体应注册了订单智能体为 peer"""
        system = CustomerServiceSystem()

        return_agent = system.components["return"]
        complaint_agent = system.components["complaint"]
        order_agent = system.components["order"]

        self.assertIs(return_agent.peers.get("order"), order_agent)
        self.assertIs(complaint_agent.peers.get("order"), order_agent)

    def test_routing_registration(self):
        """接待智能体应注册了所有子智能体的路由"""
        system = CustomerServiceSystem()
        reception = system.components["reception"]

        self.assertIn("query_order", reception.sub_agents)
        self.assertIn("return_request", reception.sub_agents)
        self.assertIn("complaint", reception.sub_agents)


if __name__ == "__main__":
    unittest.main(verbosity=2)
