#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 测试与质量保障 - 03_端到端测试场景演示

本示例演示多智能体系统的端到端(E2E)测试技术：
1. 跨智能体信息传递与协作验证
2. 用户故事驱动的测试用例
3. 协作链路断言（验证智能体间是否正确调用了对等查询）
4. 异常场景测试（权限越界、状态不符、数据缺失）

【多智能体协作说明】
本示例的核心价值是展示"多智能体协作"相比"单智能体"的区别。
系统包含 4 个智能体，它们之间通过两种方式协作：

  - 路由（Routing）：接待智能体根据用户意图将请求分发给子智能体
  - 对等查询（Peer Query）：退货/投诉智能体通过 handle_peer_query()
    向订单智能体查询结构化数据，再结合自身逻辑做出判断

测试的重点不是单个智能体能不能工作，而是：
  - 退货智能体在决定是否允许退货之前，是否真的去查了订单智能体？
  - 投诉智能体是否真的获取了用户的订单历史来丰富回复？
  - 当订单状态不满足条件时，退货智能体是否基于跨智能体查询结果正确拒绝？

【E2E 测试的确定性】
每个智能体都使用真实 LLM 进行处理，测试的是整条链路：
  用户输入 → LLM 意图识别 → 路由 → 跨智能体查询 → LLM 生成回复 → 返回结果

跨智能体查询是程序化的（确保 collaboration 追踪可靠），
LLM 生成回复是真实的（确保端到端）。
没有回退机制——LLM 失败就失败，跨智能体调用失败就失败。
测试就是为了暴露问题，不是为了掩盖问题。

"""

import unittest
import json
import os
from typing import Dict, Any, Optional

# 添加companion_code目录到Python路径并设置工作目录
script_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_dir = os.path.abspath(os.path.join(script_dir, "../../"))
os.chdir(companion_code_dir)

import sys  # noqa: E402

if companion_code_dir not in sys.path:
    sys.path.insert(0, companion_code_dir)


from 下册.第7章_测试与质量保障.customer_service_system import (  # noqa: E402
    CustomerServiceSystem,
)

# =============================================================================
# 测试场景
# =============================================================================


class EndToEndTestData:
    """E2E 测试数据——只包含跨智能体协作场景"""

    def __init__(self):
        self.test_scenarios = self._load_test_scenarios()

    def _load_test_scenarios(self) -> list[Dict[str, Any]]:
        return [
            # ---------- 退货智能体 → 订单智能体 ----------
            {
                "name": "退货-跨智能体验证订单状态",
                "user_id": "user001",
                "input": "订单12345质量有问题，我想退货",
                "expected": {
                    "contains": ["request_id", "RET"],
                    "not_contains": ["error"],
                    "collaboration": {
                        "queried_agent": "order",
                        "query_type": "get_order_info",
                        "query_result": {"status": "已发货"},
                    },
                },
            },
            {
                "name": "退货-跨智能体发现状态不符",
                "user_id": "user002",
                "input": "订单67890要退货",
                "expected": {
                    "contains": ["error", "不支持"],
                    "collaboration": {
                        "queried_agent": "order",
                        "query_type": "get_order_info",
                        "query_result": {"status": "待发货"},
                    },
                },
            },
            {
                "name": "退货-跨智能体权限验证",
                "user_id": "user002",
                "input": "订单12345要退货",
                "expected": {
                    "contains": ["error", "自己"],
                    "collaboration": {
                        "queried_agent": "order",
                        "query_type": "get_order_info",
                        "query_result": {"user_id": "user001"},
                    },
                },
            },
            {
                "name": "退货-订单不存在",
                "user_id": "user001",
                "input": "订单99999要退货",
                "expected": {
                    "contains": ["error", "不存在"],
                    "collaboration": {
                        "queried_agent": "order",
                        "query_type": "get_order_info",
                    },
                },
            },
            # ---------- 投诉智能体 → 订单智能体 ----------
            {
                "name": "投诉-跨智能体查询订单历史",
                "user_id": "user001",
                "input": "你们的商品质量太差了，我要投诉",
                "expected": {
                    "contains": ["complaint_id", "投诉"],
                    "not_contains": ["error"],
                    "collaboration": {
                        "queried_agent": "order",
                        "query_type": "get_user_orders",
                        "orders_found": 2,  # user001 有 12345 和 11111
                    },
                },
            },
            {
                "name": "投诉-用户无订单历史",
                "user_id": "user999",
                "input": "服务态度差，我要投诉",
                "expected": {
                    "contains": ["complaint_id"],
                    "not_contains": ["error"],
                    "collaboration": {
                        "queried_agent": "order",
                        "query_type": "get_user_orders",
                        "orders_found": 0,
                    },
                },
            },
        ]

    def get_scenario(self, name: str) -> Optional[Dict[str, Any]]:
        for scenario in self.test_scenarios:
            if scenario["name"] == name:
                return scenario
        return None


# =============================================================================
# 测试套件
# =============================================================================


class EndToEndTestSuite(unittest.TestCase):
    """端到端测试套件——验证跨智能体协作是否正确执行"""

    def setUp(self):
        self.system = CustomerServiceSystem()
        self.test_data = EndToEndTestData()

    # ---------- 退货 → 订单 协作测试 ----------

    def test_cross_agent_return_order_verification(self):
        """退货智能体：订单状态满足条件时，成功提交退货"""
        scenario = self.test_data.get_scenario("退货-跨智能体验证订单状态")
        result = self.system.process_request(
            scenario["input"], user_id=scenario["user_id"]
        )
        self._validate_response(result, scenario["expected"])

    def test_cross_agent_return_status_rejected(self):
        """退货智能体：订单状态为「待发货」时，正确拒绝退货"""
        scenario = self.test_data.get_scenario("退货-跨智能体发现状态不符")
        result = self.system.process_request(
            scenario["input"], user_id=scenario["user_id"]
        )
        self._validate_response(result, scenario["expected"])

    def test_cross_agent_return_permission_check(self):
        """退货智能体：订单不属于当前用户时，正确拒绝退货"""
        scenario = self.test_data.get_scenario("退货-跨智能体权限验证")
        result = self.system.process_request(
            scenario["input"], user_id=scenario["user_id"]
        )
        self._validate_response(result, scenario["expected"])

    def test_cross_agent_return_nonexistent_order(self):
        """退货智能体：订单不存在时，返回错误"""
        scenario = self.test_data.get_scenario("退货-订单不存在")
        result = self.system.process_request(
            scenario["input"], user_id=scenario["user_id"]
        )
        self._validate_response(result, scenario["expected"])

    # ---------- 投诉 → 订单 协作测试 ----------

    def test_cross_agent_complaint_order_history(self):
        """投诉智能体：查询到用户有历史订单，附带在回复中"""
        scenario = self.test_data.get_scenario("投诉-跨智能体查询订单历史")
        result = self.system.process_request(
            scenario["input"], user_id=scenario["user_id"]
        )
        self._validate_response(result, scenario["expected"])

    def test_cross_agent_complaint_no_orders(self):
        """投诉智能体：用户无订单历史，仍然正常记录投诉"""
        scenario = self.test_data.get_scenario("投诉-用户无订单历史")
        result = self.system.process_request(
            scenario["input"], user_id=scenario["user_id"]
        )
        self._validate_response(result, scenario["expected"])

    # ---------- 断言工具 ----------

    def _validate_response(self, result: Dict[str, Any], expected: Dict[str, Any]):
        """验证响应内容 + 协作追踪字段"""
        response_text = json.dumps(result, ensure_ascii=False)

        for text in expected.get("contains", []):
            self.assertIn(
                text, response_text, f"响应中应包含 '{text}'，实际: {response_text}"
            )

        for text in expected.get("not_contains", []):
            self.assertNotIn(
                text, response_text, f"响应中不应包含 '{text}'，实际: {response_text}"
            )

        # 验证协作追踪
        expected_collab = expected.get("collaboration")
        if expected_collab:
            self.assertIn(
                "collaboration",
                result,
                f"响应应包含 collaboration 字段，实际: {result}",
            )
            collab = result["collaboration"]
            for key, value in expected_collab.items():
                if key == "query_result":
                    for sub_key, sub_value in value.items():
                        self.assertEqual(
                            collab.get("query_result", {}).get(sub_key),
                            sub_value,
                            f"collaboration.query_result.{sub_key} 应为 {sub_value}",
                        )
                else:
                    self.assertEqual(
                        collab.get(key),
                        value,
                        f"collaboration.{key} 应为 {value}，实际: {collab}",
                    )


# =============================================================================
# 演示与入口
# =============================================================================


def run_e2e_tests():
    """运行端到端测试"""
    print("=== 运行端到端测试 ===")
    suite = unittest.TestLoader().loadTestsFromTestCase(EndToEndTestSuite)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print(f"\n测试结果: {result.testsRun} 个测试")
    if result.failures:
        print(f"失败: {len(result.failures)} 个")
    if result.errors:
        print(f"错误: {len(result.errors)} 个")
    if not result.failures and not result.errors:
        print("所有端到端测试通过!")


def demonstrate_e2e_scenarios():
    """演示端到端测试场景"""
    print("=== 端到端测试场景演示 ===")

    system = CustomerServiceSystem()
    test_data = EndToEndTestData()

    for scenario in test_data.test_scenarios:
        print(f"\n场景: {scenario['name']}")
        print(f"用户: {scenario['user_id']}")
        print(f"输入: {scenario['input']}")

        result = system.process_request(scenario["input"], scenario["user_id"])
        print(f"输出: {json.dumps(result, ensure_ascii=False, indent=2)}")

        # 验证
        response_text = json.dumps(result, ensure_ascii=False)
        success = True
        for text in scenario["expected"].get("contains", []):
            if text not in response_text:
                success = False
                break
        for text in scenario["expected"].get("not_contains", []):
            if text in response_text:
                success = False
                break

        print(f"验证: {'通过' if success else '失败'}")
        print("-" * 50)


if __name__ == "__main__":
    project_root = os.path.join(os.path.dirname(__file__), "../../..")
    os.chdir(project_root)

    print("多智能体系统端到端测试——跨智能体协作验证")
    print("=" * 60)

    demonstrate_e2e_scenarios()
    run_e2e_tests()

    print("\n" + "=" * 60)
    print("关键要点:")
    print("1. E2E 测试验证的是多智能体之间的协作链路")
    print("2. 退货/投诉智能体通过 handle_peer_query 向订单智能体查询数据")
    print("3. 响应中的 collaboration 字段记录跨智能体调用，便于断言")
    print("4. 没有回退机制——测试就是为了暴露问题")
