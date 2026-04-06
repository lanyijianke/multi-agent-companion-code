#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 测试与质量保障 - 数据流转集成测试

CI（持续集成）的核心不是"跑所有测试"，而是验证"集成之后数据流转是否正确"。
单元测试验证单个智能体的业务逻辑（单节点），集成测试验证智能体之间的
连接是否正确（连接线）。

本文件测试的是：当 4 个智能体组装成完整的客服系统后，
- 路由是否正确（ReceptionAgent 能否将请求分发到正确的子智能体）
- 跨智能体查询是否发生（ReturnManagementAgent 是否真的调了 OrderManagementAgent）
- 数据是否完整传递（collaboration 字段、共享数据库一致性）
- 协作失败时能否优雅降级

所有测试使用 Mock LLM，不调用真实 API，毫秒级完成，适合在 CI 中频繁运行。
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
    ComplaintHandlingAgent,
    ReceptionAgent,
    CustomerServiceSystem,
)

# =============================================================================
# 测试辅助：创建带 Mock LLM 的系统
# =============================================================================


def create_system_with_mock_llm(mock_intent="return_request"):
    """创建完整的客服系统，所有智能体使用 Mock LLM。

    与真实系统（CustomerServiceSystem）的区别：
    - 真实系统使用真实 LLM 做意图识别和回复生成
    - 这里所有 LLM 调用都被 Mock，返回预定义的响应

    mock_intent: 接待智能体的 Mock LLM 返回的意图字符串
    """
    shared_db = MockDatabase()
    shared_approval = MockApprovalSystem()
    mock_llm = Mock()
    # 子智能体的 LLM 默认返回空 JSON 对象（路由测试不关心子智能体回复内容）
    mock_llm.call_model.return_value = "{}"

    # 创建接待智能体（Mock LLM 返回预定义意图）
    mock_reception_llm = Mock()
    mock_reception_llm.call_model.return_value = mock_intent
    reception_agent = ReceptionAgent(config={}, llm_client=mock_reception_llm)

    # 创建子智能体
    order_agent = OrderManagementAgent(
        config={}, database=shared_db, llm_client=mock_llm
    )
    return_agent = ReturnManagementAgent(
        config={},
        database=shared_db,
        approval_system=shared_approval,
        llm_client=mock_llm,
    )
    complaint_agent = ComplaintHandlingAgent(
        config={}, database=shared_db, llm_client=mock_llm
    )

    # 建立路由关系
    reception_agent.register_sub_agent("query_order", order_agent)
    reception_agent.register_sub_agent("return_request", return_agent)
    reception_agent.register_sub_agent("complaint", complaint_agent)

    # 建立对等协作关系
    return_agent.register_peer("order", order_agent)
    complaint_agent.register_peer("order", order_agent)

    return {
        "db": shared_db,
        "approval": shared_approval,
        "mock_llm": mock_llm,
        "reception": reception_agent,
        "order": order_agent,
        "return": return_agent,
        "complaint": complaint_agent,
    }


# =============================================================================
# 路由集成测试
# =============================================================================


class TestRoutingIntegration(unittest.TestCase):
    """验证系统组装后，请求能否被正确路由到目标智能体。

    单元测试只验证"ReceptionAgent 能识别意图"，但不验证"识别完之后
    有没有正确分发"。集成测试验证的是整条路由链路。

    通过依赖注入 Mock LLM 到 ReceptionAgent，返回预定义意图，
    验证路由分发是否正确。
    """

    def test_customer_service_system_routes_return_request(self):
        """退货请求应被路由到 ReturnManagementAgent"""
        system = create_system_with_mock_llm(mock_intent="return_request")
        reception = system["reception"]

        result = reception.process("订单12345要退货", user_id="user001")
        self.assertEqual(result.get("handled_by"), "return_request")

    def test_customer_service_system_routes_complaint(self):
        """投诉请求应被路由到 ComplaintHandlingAgent"""
        system = create_system_with_mock_llm(mock_intent="complaint")
        reception = system["reception"]

        result = reception.process("你们服务太差了", user_id="user001")
        self.assertEqual(result.get("handled_by"), "complaint")

    def test_customer_service_system_routes_order_query(self):
        """订单查询请求应被路由到 OrderManagementAgent"""
        system = create_system_with_mock_llm(mock_intent="query_order")
        reception = system["reception"]

        result = reception.process("查一下订单12345", user_id="user001")
        self.assertEqual(result.get("handled_by"), "query_order")

    def test_customer_service_system_handles_unknown_intent(self):
        """未知意图应返回错误，不崩溃"""
        system = create_system_with_mock_llm(mock_intent="unknown")
        reception = system["reception"]

        result = reception.process("今天天气怎么样", user_id="user001")
        self.assertIn("error", result)


# =============================================================================
# 跨智能体数据流转测试（核心）
# =============================================================================


class TestCrossAgentDataFlow(unittest.TestCase):
    """验证跨智能体查询是否真正发生，数据是否完整传递。

    这是 CI 中最有价值的测试类型。单元测试只验证单个智能体的逻辑，
    但无法发现"退货智能体忘记注册订单智能体为 peer"这类集成问题。

    这些测试用真实的智能体对象（不是 Mock），但 Mock 掉 LLM，
    所以能验证真实的跨智能体调用链路。
    """

    def test_return_agent_queries_order_for_status_check(self):
        """退货智能体在处理退货前，必须向订单智能体查询订单状态。

        这是最核心的数据流转测试：验证退货智能体不只是"自己判断"，
        而是真的通过 handle_peer_query 向订单智能体获取了数据。
        """
        components = create_system_with_mock_llm()
        return_agent = components["return"]
        mock_llm = components["mock_llm"]

        # Mock LLM 返回结构化 JSON（模拟真实 LLM 的输出格式）
        mock_llm.call_model.return_value = json.dumps(
            {
                "order_id": "12345",
                "request_id": "RET1000",
                "status": "已通过",
                "message": "您好，退货申请已通过。",
            },
            ensure_ascii=False,
        )

        result = return_agent.process(
            "订单12345质量有问题，我想退货", user_id="user001"
        )

        # 断言 1：跨智能体查询确实发生了
        self.assertIn("collaboration", result)
        collab = result["collaboration"]
        self.assertEqual(collab["queried_agent"], "order")
        self.assertEqual(collab["query_type"], "get_order_info")

        # 断言 2：查询结果是正确的（来自共享数据库的真实数据）
        self.assertEqual(collab["query_result"]["status"], "已发货")
        self.assertEqual(collab["query_result"]["user_id"], "user001")

        # 断言 3：退货被批准（因为订单状态为"已发货"，满足退货条件）
        self.assertNotIn("error", result)

    def test_return_agent_rejects_when_order_status_invalid(self):
        """退货智能体应基于跨智能体查询结果拒绝不满足条件的退货。

        这个测试验证的是：退货智能体不是自己编造订单状态，
        而是依赖订单智能体提供的真实数据来做判断。
        """
        components = create_system_with_mock_llm()
        return_agent = components["return"]

        # 订单 67890 状态为"待发货"，不满足退货条件
        result = return_agent.process("订单67890要退货", user_id="user002")

        # 跨智能体查询发生了
        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["query_result"]["status"], "待发货")

        # 基于查询结果，退货被程序化地拒绝了（不是 LLM 拒绝的）
        self.assertIn("error", result)
        self.assertIn("不支持退货", result["error"])

    def test_complaint_agent_queries_order_for_history(self):
        """投诉智能体在处理投诉前，应向订单智能体查询用户的历史订单。

        这验证了投诉智能体不是"凭空回复"，而是先获取了用户的订单历史，
        再基于这些数据生成更有针对性的回复。
        """
        components = create_system_with_mock_llm()
        complaint_agent = components["complaint"]
        mock_llm = components["mock_llm"]

        mock_llm.call_model.return_value = json.dumps(
            {
                "complaint_id": "COMP1001",
                "status": "已受理",
                "message": "非常抱歉给您带来不便，我们会尽快处理。",
            },
            ensure_ascii=False,
        )

        result = complaint_agent.process("你们的商品质量太差了", user_id="user001")

        # 跨智能体查询发生了
        self.assertIn("collaboration", result)
        collab = result["collaboration"]
        self.assertEqual(collab["queried_agent"], "order")
        self.assertEqual(collab["query_type"], "get_user_orders")

        # user001 有 2 个历史订单（12345 和 11111）
        self.assertEqual(collab["orders_found"], 2)

        # 投诉被正常受理
        self.assertNotIn("error", result)

    def test_complaint_without_order_history_still_works(self):
        """即使用户没有历史订单，投诉智能体也应正常工作。

        这验证了跨智能体查询返回空结果时，系统不会崩溃。
        """
        components = create_system_with_mock_llm()
        complaint_agent = components["complaint"]
        mock_llm = components["mock_llm"]

        mock_llm.call_model.return_value = json.dumps(
            {
                "complaint_id": "COMP1002",
                "status": "已受理",
                "message": "非常抱歉，我们会尽快处理您的投诉。",
            },
            ensure_ascii=False,
        )

        # user999 没有任何订单
        result = complaint_agent.process("服务态度差", user_id="user999")

        self.assertIn("collaboration", result)
        self.assertEqual(result["collaboration"]["orders_found"], 0)
        self.assertNotIn("error", result)


# =============================================================================
# 数据完整性测试
# =============================================================================


class TestDataIntegrity(unittest.TestCase):
    """验证数据在跨智能体传递过程中不会丢失或变形。

    关键原则：所有智能体共享同一个 MockDatabase 实例，
    确保看到的是同一份数据。如果数据库实例不共享，
    退货智能体查到"已发货"而订单智能体查到"待发货"，
    测试就失去了意义。
    """

    def test_shared_database_across_agents(self):
        """所有智能体必须共享同一个数据库实例"""
        system = CustomerServiceSystem()

        # 通过 is（身份比较）而非 ==（值比较）验证
        self.assertIs(
            system.components["order"].database, system.components["return"].database
        )
        self.assertIs(
            system.components["order"].database, system.components["complaint"].database
        )

    def test_data_consistency_across_operations(self):
        """多个智能体操作后，共享数据库中的数据应保持一致。

        场景：退货智能体查到订单 12345（user001），投诉智能体也查到
        user001 的历史订单包含 12345。两次查询看到的是同一份数据。
        """
        components = create_system_with_mock_llm()

        # 退货智能体查询订单 12345
        order_info = components["order"].handle_peer_query(
            "get_order_info", {"order_id": "12345"}
        )
        self.assertEqual(order_info["status"], "已发货")
        self.assertEqual(order_info["user_id"], "user001")

        # 投诉智能体查询 user001 的所有订单
        user_orders = components["order"].handle_peer_query(
            "get_user_orders", {"user_id": "user001"}
        )
        order_ids = [o["order_id"] for o in user_orders["orders"]]

        # 退货智能体看到的订单 12345，应该也在投诉智能体看到的用户订单列表中
        self.assertIn("12345", order_ids)

    def test_collaboration_field_populated_correctly(self):
        """collaboration 字段应完整记录跨智能体调用的元数据。

        这个字段是测试的"确定性锚点"——LLM 的输出不可预测，
        但 collaboration 字段是程序化附加的，完全确定性。
        """
        components = create_system_with_mock_llm()
        mock_llm = components["mock_llm"]

        mock_llm.call_model.return_value = json.dumps(
            {
                "order_id": "12345",
                "request_id": "RET1001",
                "status": "已通过",
                "message": "退货申请已通过。",
            },
            ensure_ascii=False,
        )

        result = components["return"].process("订单12345要退货", user_id="user001")

        collab = result["collaboration"]
        # 验证 collaboration 字段包含完整的调用链路信息
        self.assertIn("queried_agent", collab)
        self.assertIn("query_type", collab)
        self.assertIn("query_result", collab)
        self.assertIn("status", collab["query_result"])
        self.assertIn("user_id", collab["query_result"])


# =============================================================================
# 协作失败模式测试
# =============================================================================


class TestCollaborationFailureModes(unittest.TestCase):
    """验证当协作链路断裂时，系统能否优雅降级。

    真实环境中，智能体可能因为网络问题、配置错误或版本不匹配
    而无法找到 peer。CI 需要确保这类问题不会导致系统崩溃。
    """

    def test_return_without_order_peer_returns_error(self):
        """退货智能体找不到订单智能体时，应返回明确的错误信息"""
        db = MockDatabase()
        approval = MockApprovalSystem()
        mock_llm = Mock()

        return_agent = ReturnManagementAgent(
            config={}, database=db, approval_system=approval, llm_client=mock_llm
        )
        # 故意不注册 order peer

        result = return_agent.process("订单12345要退货", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("不可用", result["error"])

    def test_complaint_without_order_peer_returns_error(self):
        """投诉智能体找不到订单智能体时，应返回明确的错误信息"""
        db = MockDatabase()
        mock_llm = Mock()

        complaint_agent = ComplaintHandlingAgent(
            config={}, database=db, llm_client=mock_llm
        )
        # 故意不注册 order peer

        result = complaint_agent.process("服务态度差", user_id="user001")

        self.assertIn("error", result)
        self.assertIn("不可用", result["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
