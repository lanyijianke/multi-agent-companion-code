#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第3章 智能体上下文工程 - 上下文构建演示

本示例演示如何分层组装智能体的上下文，展示了从静态系统提示
到动态知识检索的完整上下文构建流程。

演示基于大模型的上下文构建与分层组装机制。

环境变量配置:
- model_configs.json 中的 API 密钥配置 (必需)

"""

import sys
import os
import time
import math
from typing import Dict, Any, Optional

# 添加父目录的父目录到Python路径，以便导入 model_tools
# script_dir (第3章) -> 上册 -> companion_code
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入通用组件和大模型客户端
from model_tools.env_manager import env_manager, validate_config

from retrieval_augmented_generation_demo import (
    Document,
    create_embedder,
    InMemoryVectorStore, BGEReranker,
)

class ContextBuilder:
    """
    上下文构建器 - 实现分层上下文组装

    采用统一向量存储架构：记忆和知识共存于同一个向量库中，
    通过 metadata.type 字段区分（"memory" / "knowledge"），
    体现业界主流的单库多类型实践。

    遵循"静态到动态、通用到个性、持久到临时"的递进逻辑：
    1. 系统提示层：最稳定的基础配置
    2. 用户记忆层：跨会话的个性化信息
    3. 知识检索层：与当前任务相关的外部知识
    4. 对话历史层：当前会话的交互记录
    """

    def __init__(self, system_prompts: Dict[str, str],
                 embedder=None, store=None, reranker=None):
        """
        初始化上下文构建器

        参数:
            system_prompts: 不同智能体类型的系统提示模板
            embedder: 嵌入器实例（RealEmbedder 或 FallbackEmbedder）
            store: 统一向量存储实例（InMemoryVectorStore）
            reranker: 可选的重排序器实例（BGEReranker）
        """
        self.system_prompts = system_prompts
        self.embedder = embedder
        self.reranker = reranker
        # 统一向量存储：记忆和知识共用同一个向量库，通过 metadata.type 区分
        if store is not None:
            self.unified_store = store
        elif self.embedder is not None:
            self.unified_store = InMemoryVectorStore(self.embedder)
            self._init_sample_knowledge()
        else:
            self.unified_store = None
        # 用户记忆计数器（用于生成唯一 ID）
        self._memory_counter: Dict[str, int] = {}

    def _init_sample_knowledge(self):
        """初始化示例知识库，将文档编码并存入统一向量存储"""
        sample_docs = [
            Document(
                id="kb_001",
                content="Python是一种高级编程语言，以其简洁和可读性著称。",
                metadata={"source": "编程语言介绍", "category": "programming", "language": "zh", "type": "knowledge"}
            ),
            Document(
                id="kb_002",
                content="机器学习是人工智能的一个子领域，专注于让计算机从数据中学习。",
                metadata={"source": "AI基础概念", "category": "ai", "language": "zh", "type": "knowledge"}
            ),
            Document(
                id="kb_003",
                content="上下文工程是构建智能体系统的关键技术，涉及信息管理和知识检索。",
                metadata={"source": "智能体技术", "category": "agent", "language": "zh", "type": "knowledge"}
            )
        ]
        self.unified_store.add_documents(sample_docs)

    def build_context(self, user_message: str, session_id: str, user_id: str,
                     agent_type: str = "general") -> Dict[str, Any]:
        """
        构建完整的上下文

        按照分层原则依次组装：
        1. 系统提示（最稳定）
        2. 用户记忆（个性化）
        3. 知识检索（任务相关）
        4. 对话历史（当前会话）

        参数:
            user_message: 当前用户消息
            session_id: 会话ID
            user_id: 用户ID
            agent_type: 智能体类型

        返回:
            包含完整上下文的字典
        """
        context = {
            "layers": [],
            "metadata": {
                "session_id": session_id,
                "user_id": user_id,
                "timestamp": time.time()
            }
        }

        # 第一层：系统提示（最稳定的基础配置）
        system_layer = self._build_system_layer(agent_type)
        context["layers"].append(system_layer)

        # 第二层：用户记忆（跨会话的个性化信息，向量语义召回 + 时近性评分）
        memory_layer = self._build_memory_layer(user_id, user_message)
        if memory_layer:
            context["layers"].append(memory_layer)

        # 第三层：知识检索（与当前任务相关的外部知识）
        knowledge_layer = self._build_knowledge_layer(user_message)
        if knowledge_layer:
            context["layers"].append(knowledge_layer)

        # 第四层：对话历史（当前会话的交互记录）
        history_layer = self._build_history_layer(session_id, user_message)
        context["layers"].append(history_layer)

        return context

    def _build_system_layer(self, agent_type: str) -> Dict[str, Any]:
        """构建系统提示层"""
        prompt = self.system_prompts.get(agent_type, self.system_prompts["general"])

        return {
            "name": "system_prompt",
            "content": prompt,
            "role": "system",
            "metadata": {"layer": "system", "cacheable": True}
        }

    def _build_memory_layer(self, user_id: str,
                            user_message: str = "", top_k: int = 2) -> Optional[Dict[str, Any]]:
        """
        构建用户记忆层（向量语义召回 + 时近性评分）

        检索流程：
        1. 从统一向量库召回候选，按 metadata.type="memory" 和 user_id 过滤
        2. 时近性加权重排序：语义 × 0.6 + 时近性 × 0.4
        3. 返回 top_k 条最相关的记忆
        """
        if not self.unified_store or not self.embedder:
            return None

        # 向量语义召回（多取一些，因为结果中可能混入知识文档）
        query_embedding = self.embedder.encode(user_message)
        candidates = self.unified_store.similarity_search(
            query_embedding, top_k=top_k * 3
        )

        # 按类型和用户过滤：只要该用户的记忆条目
        user_memories = [
            r for r in candidates
            if r.document.metadata.get("type") == "memory"
            and r.document.metadata.get("user_id") == user_id
        ]
        if not user_memories:
            return None

        # 时近性加权重排序
        now = time.time()
        for result in user_memories:
            last_accessed = result.document.metadata.get("last_accessed_at", now)
            days_since_access = (now - last_accessed) / 86400
            recency_score = math.exp(-days_since_access / 30)

            result.final_score = result.score * 0.6 + recency_score * 0.4

        user_memories.sort(key=lambda r: r.final_score, reverse=True)
        top_memories = user_memories[:top_k]

        for result in top_memories:
            result.document.metadata["last_accessed_at"] = now
            result.document.metadata["access_count"] = result.document.metadata.get("access_count", 0) + 1

        memory_text = "\n".join([f"- {r.document.content}" for r in top_memories])

        return {
            "name": "user_memory",
            "content": f"用户背景信息：\n{memory_text}",
            "role": "system",
            "metadata": {"layer": "memory", "source": "user_profile"}
        }

    def _build_knowledge_layer(self, user_message: str) -> Optional[Dict[str, Any]]:
        """构建知识检索层（从统一向量库中检索 type=knowledge 的文档）"""
        if self.unified_store is None or self.embedder is None:
            return None

        # 向量语义检索（多取一些，因为结果中可能混入记忆条目）
        query_embedding = self.embedder.encode(user_message)
        candidates = self.unified_store.similarity_search(query_embedding, top_k=6)

        # 按类型过滤：只要知识文档
        results = [
            r for r in candidates
            if r.document.metadata.get("type") == "knowledge"
        ]

        if not results:
            return None

        # 重排 rank（过滤后重新编号）
        for i, r in enumerate(results):
            r.rank = i + 1

        # 可选：使用重排序模型精排
        if self.reranker:
            results = self.reranker.rerank(user_message, results, top_k=2)

        knowledge_parts = []
        for result in results[:2]:
            knowledge_parts.append(
                f"[参考资料 {result.rank}]\n来源：{result.document.metadata.get('source', '未知')}\n内容：{result.document.content}"
            )

        content = "相关参考资料：\n" + "\n---\n".join(knowledge_parts)

        return {
            "name": "knowledge",
            "content": content,
            "role": "system",
            "metadata": {"layer": "knowledge", "sources": [r.document.metadata.get("source") for r in results[:2]]}
        }


    def _build_history_layer(self, session_id: str, user_message: str) -> Dict[str, Any]:
        """构建对话历史层"""
        # 简化的历史存储（实际应用中应持久化）
        history = getattr(self, f'_history_{session_id}', [])

        # 添加当前用户消息
        current_message = {
            "role": "user",
            "content": user_message,
            "timestamp": time.time()
        }
        history.append(current_message)

        # 保留最近的3轮对话
        recent_history = history[-3:] if len(history) > 3 else history

        # 格式化为对话历史
        history_parts = []
        for msg in recent_history:
            history_parts.append(f"{msg['role']}: {msg['content']}")

        content = "\n".join(history_parts)

        # 保存历史以供下次使用
        setattr(self, f'_history_{session_id}', history)

        return {
            "name": "conversation_history",
            "content": content,
            "role": "history",
            "metadata": {"layer": "history", "turns": len(recent_history)}
        }

    def add_user_memory(self, user_id: str, content: str, source: str = "explicit"):
        """添加用户记忆，存入统一向量存储，metadata 中标记 type 为 memory"""
        if self.unified_store is None:
            return

        now = time.time()
        self._memory_counter[user_id] = self._memory_counter.get(user_id, 0) + 1
        memory_id = f"mem_{user_id}_{self._memory_counter[user_id]}"

        self.unified_store.add_documents([
            Document(
                id=memory_id,
                content=content,
                metadata={
                    "user_id": user_id,
                    "timestamp": now,
                    "last_accessed_at": now,
                    "access_count": 0,
                    "source": source,
                    "type": "memory",
                }
            )
        ])


def demo_context_building():
    """演示上下文构建过程"""
    print("=" * 60)
    print("🚀 第3章示例：上下文构建演示")
    print("=" * 60)

    # 检查配置
    if not validate_config():
        print("⚠️  错误：未设置API密钥")
        print("   请在 model_configs.json 中配置有效的 API 密钥")
        return
    else:
        print("✅ 已检测到API密钥，使用大模型生成对话摘要")
        config = env_manager.get_model_config()
        print(f"   模型：{config['model']}")
        print()

    # 初始化系统提示
    system_prompts = {
        "general": """你是通用智能助手，可以帮助用户解答各种问题。
请保持友好、专业和有帮助的沟通风格。""",

        "technical": """你是技术专家，擅长编程和系统设计。
请提供准确的技术信息和最佳实践建议。"""
    }

    # 初始化知识检索组件：优先使用真实嵌入模型，回退到本地方案
    print("🔧 初始化知识检索组件...")
    embedder, is_real = create_embedder()

    # 可选：初始化重排序器
    reranker = None
    if is_real:
        try:
            reranker = BGEReranker()
        except Exception as e:
            print(f"⚠️ 重排序模型不可用: {e}")

    # 创建上下文构建器（注入嵌入器和重排序器，知识库自动填充）
    builder = ContextBuilder(
        system_prompts,
        embedder=embedder,
        reranker=reranker,
    )

    # 添加一些用户记忆
    builder.add_user_memory("user123", "用户是Python开发者，喜欢使用机器学习技术")
    builder.add_user_memory("user123", "用户经常询问智能体相关的问题")

    # 模拟对话场景
    print("\n📝 场景1: 技术问题咨询")
    context1 = builder.build_context(
        user_message="如何在Python中实现上下文压缩？",
        session_id="session_001",
        user_id="user123",
        agent_type="technical"
    )

    print(f"构建的上下文包含 {len(context1['layers'])} 层：")
    for layer in context1["layers"]:
        print(f"  • {layer['name']}")

    print("\n📄 上下文内容预览:")
    for layer in context1["layers"]:
        preview = layer["content"][:100] + "..." if len(layer["content"]) > 100 else layer["content"]
        print(f"  {layer['name'].upper()}: {preview}")

    print("\n✅ 演示完成！")


if __name__ == "__main__":
    demo_context_building()
