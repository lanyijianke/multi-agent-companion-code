#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 测试与质量保障 - 客服系统标靶

本章的测试案例围绕这个客服系统展开，系统包含 4 个智能体：
  - ReceptionAgent: 接待智能体（意图识别 + 路由）
  - OrderManagementAgent: 订单智能体（数据查询 + 对等接口）
  - ReturnManagementAgent: 退货智能体（跨智能体查询 + 业务规则）
  - ComplaintHandlingAgent: 投诉智能体（跨智能体查询 + 用户画像）

智能体之间通过两种方式协作：
  - 路由（Routing）：接待智能体根据用户意图将请求分发给子智能体
  - 对等查询（Peer Query）：退货/投诉智能体通过 handle_peer_query()
    向订单智能体查询结构化数据，再结合自身逻辑做出判断

本文件是三段测试共享的系统标靶：
  - 7.3 单元测试：模拟 LLM，验证单个智能体业务逻辑
  - 7.4 集成测试：模拟 LLM，验证智能体组装后的数据流转
  - 7.5 端到端测试：真实 LLM，验证完整协作链路
"""

import json
import time
import re
import os
from typing import Dict, Any, Optional

# 添加companion_code目录到Python路径并设置工作目录
script_dir = os.path.dirname(os.path.abspath(__file__))
companion_code_dir = os.path.abspath(os.path.join(script_dir, "../../"))
os.chdir(companion_code_dir)

import sys  # noqa: E402

if companion_code_dir not in sys.path:
    sys.path.insert(0, companion_code_dir)

try:
    from model_tools.model_client import get_client
except ImportError as e:
    print(f"导入model_tools失败: {e}")
    sys.exit(1)

# =============================================================================

# 测试基础设施

# =============================================================================


class MockDatabase:
    """模拟数据库——所有智能体共享同一个实例"""

    def __init__(self):

        self.orders = {
            "12345": {
                "order_id": "12345",
                "user_id": "user001",
                "status": "已发货",
                "tracking_number": "SF1234567890",
                "created_at": time.time() - 86400,
            },
            "67890": {
                "order_id": "67890",
                "user_id": "user002",
                "status": "待发货",
                "tracking_number": None,
                "created_at": time.time() - 3600,
            },
            "11111": {
                "order_id": "11111",
                "user_id": "user001",
                "status": "已取消",
                "tracking_number": None,
                "created_at": time.time() - 172800,
            },
        }

        self.complaints = []

    def get_order(self, order_id: str) -> Optional[Dict[str, Any]]:

        return self.orders.get(order_id)

    def save_complaint(self, complaint: Dict[str, Any]):

        self.complaints.append(complaint)


class MockApprovalSystem:
    """模拟审批系统"""

    def __init__(self):

        self.requests = {}

        self.next_id = 1000

    def submit_return_request(self, request: Dict[str, Any]) -> Dict[str, Any]:

        request_id = f"RET{self.next_id}"

        self.next_id += 1

        self.requests[request_id] = {
            **request,
            "status": "pending",
            "submitted_at": time.time(),
        }

        return {"request_id": request_id, "status": "pending"}


# =============================================================================

# 智能体

# =============================================================================


class ReceptionAgent:
    """接待智能体



    职责：使用 LLM 识别用户意图，将请求路由到对应的子智能体。

    """

    def __init__(self, config: Dict[str, Any], llm_client=None):

        self.config = config

        self.sub_agents: Dict[str, Any] = {}

        self.conversation_history: Dict[str, Any] = {}

        companion_code_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "../../")
        )

        if os.getcwd() != companion_code_dir:

            os.chdir(companion_code_dir)

        self.llm_client = llm_client if llm_client is not None else get_client()

    def register_sub_agent(self, intent: str, agent):

        self.sub_agents[intent] = agent

    def process(self, user_input: str, user_id: Optional[str] = None) -> Dict[str, Any]:

        user_id = user_id or "anonymous"

        if user_id not in self.conversation_history:

            self.conversation_history[user_id] = []

        self.conversation_history[user_id].append(
            {"timestamp": time.time(), "input": user_input, "type": "user"}
        )

        intent = self._analyze_intent(user_input)

        if intent not in self.sub_agents:

            response = {"error": f"不支持的服务类型: {intent}"}

        else:

            agent = self.sub_agents[intent]

            response = agent.process(user_input, user_id=user_id)

            response["handled_by"] = intent

        self.conversation_history[user_id].append(
            {"timestamp": time.time(), "output": response, "type": "system"}
        )

        return response

    def _analyze_intent(self, text: str) -> str:
        """使用 LLM 进行意图识别，没有回退机制"""

        system_prompt = """你是一个客服智能体的意图识别专家。



支持的意图类型：

- query_order: 查询订单状态、订单信息等

- return_request: 退货、退款申请

- complaint: 投诉、反馈不满



请只返回意图类型，不需要其他解释。如果无法识别，返回"unknown"。



用户输入: {user_input}

意图:"""

        try:

            response = self.llm_client.call_model(
                prompt=text,
                system_prompt=system_prompt.strip(),
                max_tokens=50,
                temperature=0.1,
            )

            intent = response.strip().lower()

            # 归一化 LLM 返回值

            intent_aliases = {
                "query": "query_order",
                "order": "query_order",
                "order_query": "query_order",
                "order_status": "query_order",
                "查询订单": "query_order",
                "return": "return_request",
                "refund": "return_request",
                "退货": "return_request",
                "退款": "return_request",
                "compl": "complaint",
                "complain": "complaint",
                "投诉": "complaint",
                "feedback": "complaint",
            }

            if intent in intent_aliases:

                intent = intent_aliases[intent]

            valid_intents = ["query_order", "return_request", "complaint", "unknown"]

            if intent in valid_intents:

                return intent

            return "unknown"

        except Exception as e:

            # 不做回退——让测试暴露问题

            raise RuntimeError(f"LLM 意图识别失败: {e}") from e


class OrderManagementAgent:
    """订单管理智能体



    两个职责：

    1. 处理用户订单查询请求（process）——使用 LLM 生成自然语言回复

    2. 作为订单数据的权威来源，向其他智能体提供结构化查询（handle_peer_query）

    """

    def __init__(self, config: Dict[str, Any], database=None, llm_client=None):

        self.config = config

        self.database = database or MockDatabase()

        self.peers: Dict[str, Any] = {}

        if llm_client is not None:

            self.llm_client = llm_client

        else:

            companion_code_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../")
            )

            if os.getcwd() != companion_code_dir:

                os.chdir(companion_code_dir)

            self.llm_client = get_client()

    def register_peer(self, name: str, agent):

        self.peers[name] = agent

    def handle_peer_query(self, query_type: str, params: dict) -> dict:
        """处理来自其他智能体的结构化查询（对等查询接口）



        这是智能体间的"内部 API"，与面向用户的 process() 不同：

        - process() 面向用户，通过 LLM 生成自然语言回复

        - handle_peer_query() 面向其他智能体，返回纯结构化数据

        """

        if query_type == "get_order_info":

            order_id = params.get("order_id")

            order = self.database.get_order(order_id)

            if not order:

                return {"error": f"订单 {order_id} 不存在"}

            return {
                "order_id": order_id,
                "status": order["status"],
                "user_id": order["user_id"],
                "tracking_number": order.get("tracking_number"),
            }

        elif query_type == "get_user_orders":

            user_id = params.get("user_id")

            orders = [
                {"order_id": o["order_id"], "status": o["status"]}
                for o in self.database.orders.values()
                if o["user_id"] == user_id
            ]

            return {"orders": orders}

        else:

            return {"error": f"不支持的查询类型: {query_type}"}

    def process(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """使用 LLM 处理用户的订单查询请求"""

        order_id = self._extract_order_id(user_input)

        # 先查数据库获取订单信息

        if not order_id:

            return {"error": "请提供订单号"}

        order = self.database.get_order(order_id)

        if not order:

            return {"error": f"未找到订单 {order_id}"}

        if order["user_id"] != user_id and user_id != "admin":

            return {"error": "无权查看此订单信息"}

        # 将订单数据作为上下文，交给 LLM 生成自然语言回复

        order_context = json.dumps(order, ensure_ascii=False)

        system_prompt = f"""你是一个专业的订单查询助手。

根据系统提供的订单数据，用友好、专业的语气回复用户。



用户ID: {user_id}

订单数据: {order_context}



请用JSON格式返回，包含以下字段：

- order_id: 订单号

- status: 订单状态

- message: 给用户的自然语言回复

"""

        response_text = self.llm_client.call_model(
            prompt=user_input,
            system_prompt=system_prompt.strip(),
            max_tokens=500,
            temperature=0.2,
        )

        result = json.loads(response_text.strip())

        result["status"] = order["status"]  # 确保状态字段准确

        return result

    @staticmethod
    def _extract_order_id(text: str) -> Optional[str]:

        match = re.search(r"(\d{5,})", text)

        return match.group(1) if match else None


class ReturnManagementAgent:
    """退货管理智能体



    核心特征：处理退货申请时，先向订单智能体发起对等查询获取订单信息，

    然后将查询结果作为上下文交给 LLM，由 LLM 生成最终回复。

    这就是"跨智能体协作"——退货智能体自己没有订单数据，

    它需要"问"订单智能体，再结合 LLM 的理解能力来完成业务。

    """

    def __init__(
        self,
        config: Dict[str, Any],
        database=None,
        approval_system=None,
        llm_client=None,
    ):

        self.config = config

        self.database = database or MockDatabase()

        self.approval_system = approval_system or MockApprovalSystem()

        self.peers: Dict[str, Any] = {}

        if llm_client is not None:

            self.llm_client = llm_client

        else:

            companion_code_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../")
            )

            if os.getcwd() != companion_code_dir:

                os.chdir(companion_code_dir)

            self.llm_client = get_client()

    def register_peer(self, name: str, agent):

        self.peers[name] = agent

    def process(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """处理退货申请：跨智能体查询 + LLM 生成回复"""

        order_id = self._extract_order_id(user_input)

        if not order_id:

            return {"error": "请提供订单号"}

        # === 第一步：跨智能体查询，向订单智能体获取订单信息 ===

        order_agent = self.peers.get("order")

        if not order_agent:

            return {"error": "订单服务不可用，无法处理退货申请"}

        order_info = order_agent.handle_peer_query(
            "get_order_info", {"order_id": order_id}
        )

        # 构建协作追踪——让测试能断言跨智能体查询是否发生

        collaboration = {
            "queried_agent": "order",
            "query_type": "get_order_info",
            "query_result": {
                "status": order_info.get("status"),
                "user_id": order_info.get("user_id"),
            },
        }

        # 基于查询结果做业务规则判断（硬规则，不交给 LLM）

        if order_info.get("error"):

            return {"error": order_info["error"], "collaboration": collaboration}

        if order_info["status"] not in ["已发货", "已收货"]:

            return {
                "error": f"订单状态为「{order_info['status']}」，不支持退货",
                "collaboration": collaboration,
            }

        if order_info["user_id"] != user_id:

            return {"error": "只能申请自己订单的退货", "collaboration": collaboration}

        # 通过所有检查，提交退货申请

        reason = self._extract_reason(user_input)

        approval_result = self.approval_system.submit_return_request(
            {
                "order_id": order_id,
                "user_id": user_id,
                "reason": reason or "用户申请",
                "description": user_input,
            }
        )

        # === 第二步：将跨智能体查询结果和业务数据交给 LLM 生成回复 ===

        order_context = json.dumps(order_info, ensure_ascii=False)

        system_prompt = f"""你是一个专业的退货管理助手。

用户申请退货，系统已通过跨智能体查询获取到订单信息并完成业务校验。



退货申请编号: {approval_result["request_id"]}

订单数据: {order_context}

用户ID: {user_id}



请用JSON格式返回，包含以下字段：

- order_id: 订单号

- request_id: 退货申请编号

- status: 申请状态

- message: 给用户的自然语言回复

"""

        response_text = self.llm_client.call_model(
            prompt=user_input,
            system_prompt=system_prompt.strip(),
            max_tokens=500,
            temperature=0.2,
        )

        result = json.loads(response_text.strip())

        result["request_id"] = approval_result["request_id"]  # 确保编号准确

        result["collaboration"] = collaboration

        return result

    @staticmethod
    def _extract_order_id(text: str) -> Optional[str]:

        match = re.search(r"(\d{5,})", text)

        return match.group(1) if match else None

    @staticmethod
    def _extract_reason(text: str) -> Optional[str]:

        reasons = ["质量问题", "不满意", "尺码不符", "发错货"]

        for reason in reasons:

            if reason in text:

                return reason

        return None


class ComplaintHandlingAgent:
    """投诉处理智能体



    核心特征：记录投诉时，先向订单智能体查询该用户的历史订单，

    然后将订单上下文和投诉内容一起交给 LLM，生成更有针对性的回复。

    这体现了"信息跨智能体流动"的价值——投诉智能体本身不存储订单数据，

    但通过协作能获取到完整的用户画像，结合 LLM 理解能力提供更好的服务。

    """

    def __init__(self, config: Dict[str, Any], database=None, llm_client=None):

        self.config = config

        self.database = database or MockDatabase()

        self.peers: Dict[str, Any] = {}

        if llm_client is not None:

            self.llm_client = llm_client

        else:

            companion_code_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../")
            )

            if os.getcwd() != companion_code_dir:

                os.chdir(companion_code_dir)

            self.llm_client = get_client()

    def register_peer(self, name: str, agent):

        self.peers[name] = agent

    def process(self, user_input: str, user_id: str) -> Dict[str, Any]:
        """处理投诉：跨智能体查询 + LLM 生成回复"""

        complaint_id = f"COMP{int(time.time())}"

        # === 第一步：跨智能体查询，向订单智能体获取用户的历史订单 ===

        order_agent = self.peers.get("order")

        if not order_agent:

            return {"error": "订单服务不可用，无法查询关联订单"}

        order_result = order_agent.handle_peer_query(
            "get_user_orders", {"user_id": user_id}
        )

        user_orders = order_result.get("orders", [])

        collaboration = {
            "queried_agent": "order",
            "query_type": "get_user_orders",
            "orders_found": len(user_orders),
        }

        # 记录投诉到数据库（附带关联订单）

        complaint = {
            "id": complaint_id,
            "user_id": user_id,
            "content": user_input,
            "status": "pending",
            "created_at": time.time(),
            "related_orders": [o["order_id"] for o in user_orders],
        }

        self.database.save_complaint(complaint)

        # === 第二步：将跨智能体查询结果作为上下文，交给 LLM 生成回复 ===

        order_context = (
            json.dumps(user_orders, ensure_ascii=False) if user_orders else "无历史订单"
        )

        system_prompt = f"""你是一个专业的投诉处理助手。

用户提交了投诉，系统已通过跨智能体查询获取到该用户的历史订单信息。



投诉编号: {complaint_id}

用户ID: {user_id}

用户历史订单: {order_context}

用户投诉内容: {user_input}



请认真倾听用户的投诉，结合用户的订单历史，提供专业、有同理心的回复。

如果用户有历史订单，在回复中提及这些订单以体现你了解用户的情况。



请用JSON格式返回，包含以下字段：

- complaint_id: 投诉编号

- status: 处理状态

- message: 给用户的自然语言回复

"""

        response_text = self.llm_client.call_model(
            prompt=user_input,
            system_prompt=system_prompt.strip(),
            max_tokens=500,
            temperature=0.3,
        )

        result = json.loads(response_text.strip())

        result["complaint_id"] = complaint_id  # 确保编号准确

        result["collaboration"] = collaboration

        return result


# =============================================================================

# 系统组装

# =============================================================================


class CustomerServiceSystem:
    """完整的客服智能体系统



    负责创建所有智能体、注入共享依赖、建立协作关系。

    """

    def __init__(self):

        self.shared_database = MockDatabase()

        self.shared_approval_system = MockApprovalSystem()

        self.components = {}

        self._init_components()

        self._setup_collaboration()

    def _init_components(self):

        self.components["reception"] = ReceptionAgent(config={})

        self.components["order"] = OrderManagementAgent(
            config={}, database=self.shared_database
        )

        self.components["return"] = ReturnManagementAgent(
            config={},
            database=self.shared_database,
            approval_system=self.shared_approval_system,
        )

        self.components["complaint"] = ComplaintHandlingAgent(
            config={}, database=self.shared_database
        )

    def _setup_collaboration(self):
        """建立智能体间的路由关系和对等协作关系"""

        reception = self.components["reception"]

        # 路由：接待 → 子智能体

        reception.register_sub_agent("query_order", self.components["order"])

        reception.register_sub_agent("return_request", self.components["return"])

        reception.register_sub_agent("complaint", self.components["complaint"])

        # 对等查询：子智能体之间的跨智能体协作

        self.components["return"].register_peer("order", self.components["order"])

        self.components["complaint"].register_peer("order", self.components["order"])

        print("协作关系:")

        print("  Reception -> Order / Return / Complaint  (路由)")

        print("  Return -> Order                          (对等查询: 订单状态)")

        print("  Complaint -> Order                       (对等查询: 订单历史)")

    def process_request(
        self, user_input: str, user_id: Optional[str] = None
    ) -> Dict[str, Any]:

        return self.components["reception"].process(user_input, user_id=user_id)
