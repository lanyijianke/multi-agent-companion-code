#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 测试与质量保障 - 数据流转集成测试演示

与 pytest 静默通过的测试不同，本演示以可读的方式展示：
- 每个智能体之间到底传了什么数据
- collaboration 字段记录了哪些协作信息
- 共享数据库是否真的共享
- 协作链路断裂时的降级行为
"""

import json
import os
import sys
import time
from unittest.mock import Mock

script_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_dir = os.path.abspath(os.path.join(script_dir, "../../"))
os.chdir(companion_code_dir)
sys.path.insert(0, companion_code_dir)

from 下册.第7章_测试与质量保障.customer_service_system import (  # noqa: E402
    MockDatabase,
    MockApprovalSystem,
    OrderManagementAgent,
    ReturnManagementAgent,
    ComplaintHandlingAgent,
    CustomerServiceSystem,
)


def create_system_with_mock_llm():
    """创建完整的客服系统，所有智能体使用 Mock LLM。"""
    shared_db = MockDatabase()
    shared_approval = MockApprovalSystem()
    mock_llm = Mock()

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

    # 建立对等协作关系
    return_agent.register_peer("order", order_agent)
    complaint_agent.register_peer("order", order_agent)

    return {
        "db": shared_db,
        "approval": shared_approval,
        "mock_llm": mock_llm,
        "order": order_agent,
        "return": return_agent,
        "complaint": complaint_agent,
    }


def print_separator(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def demo_routing():
    """演示路由集成：请求是否被分发到正确的智能体。"""
    print_separator("路由集成测试")

    system = CustomerServiceSystem()
    reception = system.components["reception"]

    test_cases = [
        ("退货请求 → 退货智能体", "订单12345要退货", "user001", "return_request"),
        ("投诉请求 → 投诉智能体", "你们服务太差了", "user001", "complaint"),
        ("订单查询 → 订单智能体", "查一下订单12345", "user001", "query_order"),
        ("未知意图 → 错误提示", "今天天气怎么样", "user001", None),
    ]

    from unittest.mock import patch

    for name, user_input, user_id, expected_intent in test_cases:
        with patch.object(reception, "_analyze_intent", return_value=expected_intent):
            result = reception.process(user_input, user_id=user_id)

        routed_to = result.get("handled_by", "未分发")
        if expected_intent is None:
            status = "error" in result and "不支持" in result.get("error", "")
            verdict = "PASS" if status else "FAIL"
            print(f"\n  {name}")
            print(f"    输入: {user_input}")
            print(f"    结果: {result.get('error', routed_to)}")
        else:
            match = routed_to == expected_intent
            verdict = "PASS" if match else "FAIL"
            print(f"\n  {name}")
            print(f"    输入: {user_input}")
            print(f"    路由到: {routed_to}")
            print(f"    预期: {expected_intent}")
        print(f"    验证: {verdict}")


def demo_data_flow():
    """演示跨智能体数据流转：退货和投诉智能体是否真的查询了订单智能体。"""
    print_separator("跨智能体数据流转测试")

    components = create_system_with_mock_llm()
    mock_llm = components["mock_llm"]
    return_agent = components["return"]
    complaint_agent = components["complaint"]

    # 配置 Mock LLM 返回结构化 JSON
    mock_llm.call_model.return_value = json.dumps(
        {"status": "已通过", "message": "退货申请已通过。"}, ensure_ascii=False
    )

    # ---- 场景1: 退货 → 订单 查询 ----
    print("\n  场景: 退货智能体向订单智能体查询订单状态")
    print("    输入: '订单12345质量有问题，我想退货', user_id='user001'")
    result = return_agent.process("订单12345质量有问题，我想退货", user_id="user001")

    collab = result.get("collaboration", {})
    print("    数据流转路径: 退货智能体 → 订单智能体 (handle_peer_query)")
    print(f"    查询类型: {collab.get('query_type')}")
    print(f"    查询结果: 订单状态 = {collab.get('query_result', {}).get('status')}")
    print(f"    查询结果: 用户归属 = {collab.get('query_result', {}).get('user_id')}")
    print(
        f"    业务判断: {'允许退货' if 'error' not in result else '拒绝: ' + result.get('error', '')}"
    )
    print(f"    验证: collaboration 字段存在 = {'是' if collab else '否'}")

    # ---- 场景2: 退货基于查询结果拒绝 ----
    print("\n  场景: 退货智能体基于跨智能体查询结果拒绝退货")
    print("    输入: '订单67890要退货', user_id='user002'")
    result2 = return_agent.process("订单67890要退货", user_id="user002")

    collab2 = result2.get("collaboration", {})
    print("    数据流转路径: 退货智能体 → 订单智能体 (handle_peer_query)")
    print(f"    查询结果: 订单状态 = {collab2.get('query_result', {}).get('status')}")
    print(f"    业务判断: {result2.get('error', '允许退货')} (由代码判断，不经过 LLM)")
    print("    LLM 是否被调用: 否 (拒绝逻辑是程序化的)")

    # ---- 场景3: 投诉 → 订单 查询 ----
    print("\n  场景: 投诉智能体向订单智能体查询用户历史订单")
    print("    输入: '你们的商品质量太差了', user_id='user001'")
    result3 = complaint_agent.process("你们的商品质量太差了", user_id="user001")

    collab3 = result3.get("collaboration", {})
    print("    数据流转路径: 投诉智能体 → 订单智能体 (handle_peer_query)")
    print(f"    查询类型: {collab3.get('query_type')}")
    print(f"    查询结果: 找到 {collab3.get('orders_found', 0)} 个历史订单")
    print(
        f"    业务判断: {'正常受理' if 'error' not in result3 else result3.get('error', '')}"
    )

    # ---- 场景4: 无历史订单 ----
    print("\n  场景: 用户无历史订单时投诉仍正常工作")
    print("    输入: '服务态度差', user_id='user999'")
    result4 = complaint_agent.process("服务态度差", user_id="user999")

    collab4 = result4.get("collaboration", {})
    print("    数据流转路径: 投诉智能体 → 订单智能体 (handle_peer_query)")
    print(f"    查询结果: 找到 {collab4.get('orders_found', 0)} 个历史订单")
    print(
        f"    业务判断: {'正常受理 (无订单也能投诉)' if 'error' not in result4 else result4.get('error', '')}"
    )


def demo_data_integrity():
    """演示数据完整性：共享数据库和 collaboration 字段。"""
    print_separator("数据完整性测试")

    system = CustomerServiceSystem()
    order = system.components["order"]
    ret = system.components["return"]
    complaint = system.components["complaint"]

    # ---- 共享数据库 ----
    print("\n  场景: 所有智能体共享同一个数据库实例")
    same_db = order.database is ret.database is complaint.database
    print(f"    order.database is return.database: {order.database is ret.database}")
    print(
        f"    order.database is complaint.database: {order.database is complaint.database}"
    )
    print(f"    结论: {'共享同一个实例 (PASS)' if same_db else '不共享 (FAIL)'}")

    # ---- 跨操作数据一致性 ----
    print("\n  场景: 跨操作数据一致性（退货和投诉看到同一份数据）")
    order_info = order.handle_peer_query("get_order_info", {"order_id": "12345"})
    user_orders = order.handle_peer_query("get_user_orders", {"user_id": "user001"})

    order_ids_from_list = [o["order_id"] for o in user_orders["orders"]]
    consistent = order_info["order_id"] in order_ids_from_list
    print(
        f"    退货查询订单 12345: 状态 = {order_info['status']}, 用户 = {order_info['user_id']}"
    )
    print(f"    投诉查询 user001 的订单: {order_ids_from_list}")
    print(f"    退货看到的 12345 也在投诉的列表中: {consistent}")
    print(f"    结论: {'数据一致 (PASS)' if consistent else '数据不一致 (FAIL)'}")

    # ---- collaboration 字段完整性 ----
    print("\n  场景: collaboration 字段完整记录跨智能体调用")
    from unittest.mock import Mock

    mock_llm = Mock()
    mock_llm.call_model.return_value = json.dumps(
        {"status": "已通过", "message": "退货申请已通过。"}, ensure_ascii=False
    )

    test_return = ReturnManagementAgent(
        config={},
        database=order.database,
        approval_system=MockApprovalSystem(),
        llm_client=mock_llm,
    )
    test_return.register_peer("order", order)

    r = test_return.process("订单12345要退货", user_id="user001")
    collab = r["collaboration"]
    has_all = all(k in collab for k in ["queried_agent", "query_type", "query_result"])
    print(f"    collaboration.queried_agent = {collab.get('queried_agent')}")
    print(f"    collaboration.query_type = {collab.get('query_type')}")
    print(
        f"    collaboration.query_result = {{status: {collab.get('query_result', {}).get('status')}, "
        f"user_id: {collab.get('query_result', {}).get('user_id')}}}"
    )
    print(f"    字段完整性: {list(collab.keys())}")
    print(f"    结论: {'完整 (PASS)' if has_all else '不完整 (FAIL)'}")


def demo_failure_modes():
    """演示协作失败模式。"""
    print_separator("协作失败模式测试")

    db = MockDatabase()
    mock_llm = Mock()

    # ---- 退货没有订单 peer ----
    print("\n  场景: 退货智能体找不到订单智能体 (peer 未注册)")
    print("    设置: 不注册 order peer")
    return_no_peer = ReturnManagementAgent(
        config={},
        database=db,
        approval_system=MockApprovalSystem(),
        llm_client=mock_llm,
    )
    result = return_no_peer.process("订单12345要退货", user_id="user001")

    has_error = "error" in result
    has_msg = "不可用" in result.get("error", "")
    print("    输入: '订单12345要退货', user_id='user001'")
    print(f"    返回: {json.dumps(result, ensure_ascii=False)}")
    print(
        f"    结论: {'返回明确错误信息，未崩溃 (PASS)' if has_error and has_msg else '未正确处理 (FAIL)'}"
    )

    # ---- 投诉没有订单 peer ----
    print("\n  场景: 投诉智能体找不到订单智能体 (peer 未注册)")
    print("    设置: 不注册 order peer")
    complaint_no_peer = ComplaintHandlingAgent(
        config={}, database=db, llm_client=mock_llm
    )
    result2 = complaint_no_peer.process("服务态度差", user_id="user001")

    has_error2 = "error" in result2
    has_msg2 = "不可用" in result2.get("error", "")
    print("    输入: '服务态度差', user_id='user001'")
    print(f"    返回: {json.dumps(result2, ensure_ascii=False)}")
    print(
        f"    结论: {'返回明确错误信息，未崩溃 (PASS)' if has_error2 and has_msg2 else '未正确处理 (FAIL)'}"
    )


if __name__ == "__main__":
    print("多智能体客服系统 - 数据流转集成测试演示")
    print("验证目标: 智能体组装后，数据流转是否正确、完整、可靠")

    start = time.time()
    demo_routing()
    demo_data_flow()
    demo_data_integrity()
    demo_failure_modes()

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"  全部演示完成，耗时 {elapsed:.2f}s")
    print(f"{'='*60}")
