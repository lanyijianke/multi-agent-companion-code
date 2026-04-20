#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第3章 智能体上下文工程 - 检索增强生成(RAG)管道演示

本示例演示完整的RAG流程：从文本编码到向量检索，再到上下文格式化。
优先使用硅基流动(SiliconFlow)的BGE-M3真实嵌入模型进行语义检索，
当嵌入服务不可用时自动回退到基于字符n-gram的本地检索。

演示基于大模型的检索增强生成(RAG)机制。

环境变量配置:
- model_configs.json 中的 API 密钥配置 (必需，用于生成回答)
- SiliconFlow API Key: 已在 model_configs.json 中配置 (用于嵌入向量)
"""

import sys
import os
import hashlib
import re
import numpy as np
import faiss
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

# 添加父目录的父目录到Python路径，以便导入 model_tools
# script_dir (第3章) -> 上册 -> companion_code
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入通用组件和大模型客户端
from model_tools.env_manager import env_manager, validate_config
from model_tools.model_client import call_model, create_client


# ============================================================================
# 嵌入器实现
# ============================================================================

class RealEmbedder:
    """
    真实嵌入器 - 基于硅基流动(SiliconFlow) BGE-M3 嵌入模型

    BGE-M3 是北京智源研究院开发的多功能嵌入模型，
    支持中英文混合文本的高质量语义向量表示。
    通过 SiliconFlow 的 API 调用，无需本地部署。

    为什么选择 BGE-M3：
    - 中英文混合场景表现优异，适合技术文档检索
    - 向量维度 1024，在精度和效率之间取得了良好的平衡
    - SiliconFlow 提供免费的 API 调用额度
    """

    def __init__(self):
        """初始化真实嵌入器"""
        self.client = create_client("siliconflow")
        self.model_name = self.client.embedding_model or "Pro/BAAI/bge-m3"
        self.vector_dim = 1024  # BGE-M3 的向量维度

    def encode(self, text: str) -> np.ndarray:
        """
        将文本编码为向量（调用 SiliconFlow BGE-M3 API）

        参数:
            text: 输入文本

        返回:
            numpy 向量表示
        """
        embedding = self.client.get_embeddings(text, model=self.model_name)
        return np.array(embedding, dtype=np.float32)

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        批量编码文本

        参数:
            texts: 文本列表

        返回:
            向量矩阵 (n_texts, vector_dim)
        """
        embeddings = self.client.get_embeddings(texts, model=self.model_name)
        return np.array(embeddings, dtype=np.float32)


class FallbackEmbedder:
    """
    回退嵌入器 - 基于字符 n-gram 的轻量级本地实现

    当真实嵌入模型不可用时自动启用。
    使用字符级哈希特征模拟语义向量，仅能捕捉字面重叠，
    不具备真正的语义理解能力。适合作为演示和降级方案。
    """

    def __init__(self, vector_dim: int = 128, seed: int = 42):
        self.vector_dim = vector_dim
        np.random.seed(seed)

    def encode(self, text: str) -> np.ndarray:
        """将文本编码为向量（本地哈希方案）"""
        embedding = np.zeros(self.vector_dim, dtype=np.float32)

        # 字符级特征
        for char in text:
            idx = int(hashlib.md5(char.encode('utf-8')).hexdigest(), 16) % self.vector_dim
            embedding[idx] += 1.0

        # Bigram特征 (增加序列信息)
        if len(text) > 1:
            for i in range(len(text) - 1):
                bigram = text[i:i+2]
                idx = int(hashlib.md5(bigram.encode('utf-8')).hexdigest(), 16) % self.vector_dim
                embedding[idx] += 1.5

        return embedding

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """批量编码文本"""
        return np.array([self.encode(text) for text in texts])


def create_embedder() -> tuple:
    """
    创建嵌入器：优先使用真实嵌入模型，失败时回退到本地方案

    返回:
        (embedder实例, 是否使用真实嵌入的布尔值)
    """
    try:
        embedder = RealEmbedder()
        # 快速验证：编码一段测试文本，确认 API 可用
        test_vec = embedder.encode("测试连接")
        if test_vec is not None and len(test_vec) > 0:
            print(f"✅ 真实嵌入模型已就绪 (BGE-M3, 维度: {len(test_vec)})")
            return embedder, True
    except Exception as e:
        print(f"⚠️  真实嵌入模型不可用: {e}")

    print("⚠️  回退到本地字符n-gram嵌入器（语义检索能力有限）")
    return FallbackEmbedder(), False


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class Document:
    """文档数据结构"""
    id: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[np.ndarray] = None


@dataclass
class RetrievedDocument:
    """检索结果文档"""
    document: Document
    score: float
    rank: int


# ============================================================================
# 向量存储
# ============================================================================

class InMemoryVectorStore:
    """
    内存向量存储 - 基于 FAISS 的向量数据库

    内部使用 FAISS 索引进行高效向量检索，
    同时保留关键词搜索能力用于混合检索场景。
    """

    def __init__(self, embedder):
        """
        初始化向量存储

        参数:
            embedder: 嵌入器实例 (RealEmbedder 或 FallbackEmbedder)
        """
        self.embedder = embedder
        self.documents: List[Document] = []
        self.id_to_doc: Dict[str, Document] = {}
        self._index: Optional[faiss.IndexFlatIP] = None

    def add_documents(self, documents: List[Document]):
        """
        添加文档到存储

        参数:
            documents: 文档列表
        """
        for doc in documents:
            # 如果还没有嵌入，则计算嵌入
            if doc.embedding is None:
                doc.embedding = self.embedder.encode(doc.content)

            self.documents.append(doc)
            self.id_to_doc[doc.id] = doc

            # 首次添加时创建 FAISS 索引
            if self._index is None:
                self._index = faiss.IndexFlatIP(len(doc.embedding))

            # 将向量归一化后加入索引（IndexFlatIP + 归一化 = 余弦相似度）
            vec = np.array([doc.embedding], dtype=np.float32)
            faiss.normalize_L2(vec)
            self._index.add(vec)

        print(f"📚 已添加 {len(documents)} 个文档到向量存储")

    def similarity_search(self, query_embedding: np.ndarray,
                         top_k: int = 5) -> List[RetrievedDocument]:
        """
        基于 FAISS 的向量相似度检索

        参数:
            query_embedding: 查询向量
            top_k: 返回最相似的前k个文档

        返回:
            检索结果列表，按相似度降序排列
        """
        if self._index is None or not self.documents:
            return []

        # 归一化查询向量
        query_vec = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)

        # FAISS 检索
        k = min(top_k, self._index.ntotal)
        scores, indices = self._index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.documents):
                results.append(RetrievedDocument(
                    document=self.documents[idx],
                    score=float(score),
                    rank=0
                ))

        # 设置排名
        for i, result in enumerate(results):
            result.rank = i + 1

        return results

    def keyword_search(self, query: str, top_k: int = 5) -> List[RetrievedDocument]:
        """
        基于关键词的搜索

        参数:
            query: 查询文本
            top_k: 返回最相关的文档数量

        返回:
            检索结果列表
        """
        if not self.documents:
            return []

        query_lower = query.lower()
        results = []
        query_words = self._extract_query_terms(query_lower)

        for doc in self.documents:
            content_lower = doc.content.lower()
            metadata_str = str(doc.metadata).lower()

            # 计算关键词匹配分数
            score = 0
            for word in query_words:
                if word in content_lower:
                    score += 1
                if word in metadata_str:
                    score += 0.5  # 元数据匹配权重较低

            if score > 0:
                results.append(RetrievedDocument(
                    document=doc,
                    score=score,
                    rank=0
                ))

        # 按分数降序排序
        results.sort(key=lambda x: x.score, reverse=True)

        # 设置排名
        for i, result in enumerate(results[:top_k]):
            result.rank = i + 1

        return results[:top_k]

    @staticmethod
    def _extract_query_terms(query: str) -> List[str]:
        """为中英文混合查询提取可匹配的关键词。"""
        parts = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", query)
        terms = []

        for part in parts:
            if re.fullmatch(r"[a-z0-9]+", part):
                if len(part) >= 2:
                    terms.append(part)
                continue

            if len(part) < 2:
                continue

            max_size = min(4, len(part))
            for size in range(max_size, 1, -1):
                for start in range(len(part) - size + 1):
                    terms.append(part[start:start + size])

        if not terms and query.strip():
            terms.append(query.strip())

        return list(dict.fromkeys(terms))


# ============================================================================
# 重排序器实现
# ============================================================================

class BGEReranker:
    """
    BGE 重排序器 - 基于硅基流动 BAAI/bge-reranker-v2-m3

    重排序模型与向量检索的本质区别在于：向量检索用双塔模型
    分别编码 query 和 document，速度快但精度有限；重排序模型
    将 query-document 拼接后做交叉编码（Cross-Encoder），
    精度高但速度慢。因此标准流程是先粗筛再精排。
    """

    def __init__(self):
        """初始化重排序器"""
        self.client = create_client("siliconflow")
        self.model_name = self.client.rerank_model or "BAAI/bge-reranker-v2-m3"

    def rerank(self, query: str, results: List[RetrievedDocument],
               top_k: int = 5) -> List[RetrievedDocument]:
        """
        对检索结果重新排序

        参数:
            query: 用户查询文本
            results: 初步检索结果
            top_k: 返回前k个结果

        返回:
            重排序后的文档列表
        """
        if not results:
            return []

        documents = [r.document.content for r in results]

        try:
            rerank_results = self.client.rerank(
                query=query,
                documents=documents,
                top_k=top_k
            )

            if not rerank_results:
                print("    重排序返回空结果，保留原始排序")
                return results[:top_k]

            # 用重排序分数替换原始分数
            reranked = []
            for item in rerank_results:
                original = results[item["index"]]
                reranked.append(RetrievedDocument(
                    document=original.document,
                    score=item["relevance_score"],
                    rank=0
                ))

            # 设置排名
            for i, r in enumerate(reranked):
                r.rank = i + 1

            print(f"    重排序完成，从 {len(results)} 个结果中选出 {len(reranked)} 个")
            return reranked

        except Exception as e:
            print(f"    ⚠️ 重排序失败，保留原始排序: {e}")
            return results[:top_k]


# ============================================================================
# RAG 管道
# ============================================================================

class RAGPipeline:
    """
    检索增强生成(Retrieval-Augmented Generation)管道

    实现完整的RAG流程：
    1. 查询改写：生成多个查询变体
    2. 并行检索：向量搜索 + 关键词搜索
    3. 结果融合：合并并去重
    4. 上下文格式化：结构化输出
    """

    def __init__(self, vector_store: InMemoryVectorStore,
                 embedder, reranker=None):
        """
        初始化RAG管道

        参数:
            vector_store: 向量存储实例
            embedder: 嵌入器实例
            reranker: 可选的重排序模型
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(self, query: str, top_k: int = 5,
                use_hybrid: bool = True) -> List[RetrievedDocument]:
        """
        执行知识检索的核心方法

        检索流程：
        1. 向量相似度检索：基于语义相似度查找相关文档
        2. 混合检索（可选）：结合关键词搜索提高召回率
        3. 重排序（可选）：使用专门模型精确评估相关性

        参数:
            query: 用户查询文本
            top_k: 返回的最相关文档数量
            use_hybrid: 是否启用混合检索

        返回:
            检索到的文档列表，按相关性排序
        """
        print(f"🔍 开始检索查询: '{query}'")

        results = []

        # 步骤1：向量相似度检索
        print("  📊 执行向量相似度检索...")
        query_embedding = self.embedder.encode(query)
        vector_results = self.vector_store.similarity_search(
            query_embedding,
            top_k=top_k * 2  # 检索更多候选用于后续处理
        )
        results.extend(vector_results)
        print(f"    找到 {len(vector_results)} 个向量相似结果")

        # 步骤2：混合检索（可选）
        if use_hybrid:
            print("  🔤 执行关键词检索...")
            keyword_results = self.vector_store.keyword_search(query, top_k=top_k)
            print(f"    找到 {len(keyword_results)} 个关键词匹配结果")

            # 合并结果并去重
            results = self._merge_and_deduplicate(results, keyword_results)

        # 步骤3：重排序（可选）
        if self.reranker:
            print("  🔄 执行重排序...")
            results = self.reranker.rerank(query, results, top_k=top_k)

        # 截取前top_k个结果
        final_results = results[:top_k]

        print(f"✅ 检索完成，返回 {len(final_results)} 个最相关文档")
        return final_results

    def format_context(self, retrieved_docs: List[RetrievedDocument]) -> str:
        """
        将检索到的文档格式化为模型可理解的上下文

        格式化原则：
        1. 结构化注入：明确标注每段信息的来源和时间
        2. 元数据透明：让模型知道信息的可信度和时效性
        3. 清晰分隔：用分隔符区分不同的参考资料

        参数:
            retrieved_docs: retrieve方法返回的文档列表

        返回:
            格式化后的上下文字符串
        """
        if not retrieved_docs:
            return "未找到相关参考资料。"

        formatted_parts = []

        for doc in retrieved_docs:
            # 为每个检索到的文档创建结构化的格式
            formatted = f"""
[参考资料 {doc.rank}]
来源：{doc.document.metadata.get('source', '未知')}
相似度：{doc.score:.3f}
更新时间：{doc.document.metadata.get('updated_at', '未知')}
内容：{doc.document.content}
            """.strip()
            formatted_parts.append(formatted)

        # 用分隔符连接所有格式化后的文档
        return "\n---\n".join(formatted_parts)

    def query(self, user_question: str, top_k: int = 3) -> str:
        """
        执行完整的RAG查询流程

        完整流程：
        1. 查询改写：生成多个查询变体提高检索效果
        2. 并行检索：对每个查询变体执行检索
        3. 结果聚合：合并所有检索结果并去重选择最相关的
        4. 上下文格式化：将最终结果格式化为模型上下文

        参数:
            user_question: 用户的原始问题
            top_k: 返回的文档数量

        返回:
            格式化后的上下文字符串
        """
        print(f"🚀 开始RAG查询: '{user_question}'")

        # 步骤1：查询改写
        expanded_queries = self._expand_query(user_question)
        print(f"  🔄 查询改写: 生成 {len(expanded_queries)} 个查询变体")

        # 步骤2：并行检索
        all_results = []
        for q in expanded_queries:
            results = self.retrieve(q, top_k=top_k, use_hybrid=True)
            all_results.extend(results)

        # 步骤3：去重和选择
        final_docs = self._deduplicate_and_select(all_results, top_k=top_k)
        print(f"  🎯 最终选择 {len(final_docs)} 个文档")

        # 步骤4：格式化上下文
        context = self.format_context(final_docs)

        print("✅ RAG查询完成")
        return context

    def _expand_query(self, query: str) -> List[str]:
        """
        查询改写：生成多个查询变体

        通过生成问题的多个变体来提高检索的全面性和准确性。

        参数:
            query: 原始查询

        返回:
            查询变体列表
        """
        # 简化的查询改写（实际应用中可使用大模型）
        expansions = [query]  # 保留原始查询

        # 添加常见变体
        if "如何" in query:
            expansions.append(query.replace("如何", "怎么"))
        if "什么" in query:
            expansions.append(query.replace("什么", "哪些"))

        # 添加关键词扩展
        query_lower = query.lower()
        if "python" in query_lower:
            expansions.append("Python编程")
        if "机器学习" in query_lower or "ml" in query_lower:
            expansions.append("机器学习技术")

        return list(set(expansions))  # 去重

    def _merge_and_deduplicate(self, results1: List[RetrievedDocument],
                              results2: List[RetrievedDocument]) -> List[RetrievedDocument]:
        """
        合并两个检索结果列表并去重

        参数:
            results1: 第一个结果列表
            results2: 第二个结果列表

        返回:
            合并并去重后的结果列表
        """
        # 使用文档ID作为去重键
        seen_ids = set()
        merged = []

        # 先添加第一个列表的结果
        for result in results1:
            doc_id = result.document.id
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                merged.append(result)

        # 再添加第二个列表的结果（如果未出现过）
        for result in results2:
            doc_id = result.document.id
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                merged.append(result)

        return merged

    def _deduplicate_and_select(self, all_results: List[RetrievedDocument],
                               top_k: int = 5) -> List[RetrievedDocument]:
        """
        从所有检索结果中去重并选择最相关的文档

        参数:
            all_results: 所有检索结果
            top_k: 选择的数量

        返回:
            去重并排序后的结果列表
        """
        # 按文档ID去重，保留最高分的结果
        doc_scores = {}

        for result in all_results:
            doc_id = result.document.id
            if doc_id not in doc_scores or result.score > doc_scores[doc_id].score:
                doc_scores[doc_id] = result

        # 转换为列表并排序
        unique_results = list(doc_scores.values())
        unique_results.sort(key=lambda x: x.score, reverse=True)

        # 重新设置排名
        for i, result in enumerate(unique_results[:top_k]):
            result.rank = i + 1

        return unique_results[:top_k]


# ============================================================================
# 演示入口
# ============================================================================

def demo_rag_pipeline():
    """演示RAG管道的完整流程"""
    print("=" * 60)
    print("🚀 第3章示例：检索增强生成(RAG)管道演示")
    print("=" * 60)

    # 检查配置
    if not validate_config():
        print("⚠️  错误：未设置API密钥")
        print("   请在 model_configs.json 中配置有效的 API 密钥")
        return
    else:
        print("✅ 已检测到API密钥，使用大模型生成回答")
        config = env_manager.get_model_config()
        print(f"   模型：{config['model']}")
        print()

    # 初始化组件：优先使用真实嵌入，回退到本地方案
    print("🔧 初始化RAG组件...")
    embedder, is_real = create_embedder()
    vector_store = InMemoryVectorStore(embedder)

    # 初始化重排序器（可选）
    reranker = None
    if is_real:
        try:
            reranker = BGEReranker()
            print(f"✅ 重排序模型已就绪 (BGE-Reranker-v2-m3)")
        except Exception as e:
            print(f"⚠️  重排序模型不可用: {e}")

    rag_pipeline = RAGPipeline(vector_store, embedder, reranker=reranker)

    # 准备示例文档
    sample_docs = [
        Document(
            id="doc_001",
            content="Python是一种高级编程语言，以其简洁和可读性著称。",
            metadata={"source": "编程语言介绍", "updated_at": "2024-01-15", "category": "programming"}
        ),
        Document(
            id="doc_002",
            content="机器学习是人工智能的一个子领域，专注于让计算机从数据中学习。",
            metadata={"source": "AI基础概念", "updated_at": "2024-01-20", "category": "ai"}
        ),
        Document(
            id="doc_003",
            content="上下文工程是构建智能体系统的关键技术，涉及信息管理和知识检索。",
            metadata={"source": "智能体技术", "updated_at": "2024-01-25", "category": "agent"}
        ),
        Document(
            id="doc_004",
            content="RAG（Retrieval-Augmented Generation）通过外部知识检索增强大模型的生成能力。",
            metadata={"source": "智能体技术", "updated_at": "2024-01-25", "category": "agent"}
        ),
        Document(
            id="doc_005",
            content="向量数据库如Pinecone、Weaviate用于存储和检索文本嵌入向量。",
            metadata={"source": "技术工具", "updated_at": "2024-01-30", "category": "tools"}
        )
    ]

    # 添加文档到向量存储
    print("📚 添加示例文档到向量存储...")
    vector_store.add_documents(sample_docs)

    # 演示查询
    queries = [
        "什么是机器学习？",
        "如何使用Python进行编程？",
        "上下文工程是什么技术？"
    ]

    for i, query in enumerate(queries, 1):
        print(f"\n{'='*40}")
        print(f"🔍 查询 {i}: {query}")
        print(f"{'='*40}")

        # 执行RAG查询
        context = rag_pipeline.query(query, top_k=2)

        print(f"\n📄 生成的上下文:\n{context}")

        # 基于上下文的回答
        answer = generate_answer(query, context)
        print(f"\n🤖 生成的回答: {answer}")

    print(f"\n✅ RAG演示完成！")
    if is_real:
        print("💡 本次演示使用 SiliconFlow BGE-M3 真实嵌入模型进行语义检索。")
    else:
        print("💡 本次演示使用本地回退嵌入器，语义检索能力有限。")
        print("   配置 SiliconFlow API Key 后可启用真实嵌入模型。")


def generate_answer(query: str, context: str) -> str:
    """
    基于上下文生成回答

    参数:
        query: 用户查询
        context: 检索到的上下文

    返回:
        生成的回答
    """
    # 使用大模型生成回答
    print("🤖 使用大模型生成回答...")

    system_prompt = """你是一个专业的AI助手。请基于提供的上下文信息回答用户的问题。

回答要求：
1. 必须基于提供的上下文信息，不要添加外部知识
2. 如果上下文信息不足以回答，请明确说明
3. 回答要准确、客观、有条理
4. 保持回答简洁明了，不要啰嗦"""

    user_prompt = f"""基于以下上下文信息回答问题：

上下文信息：
{context}

问题：{query}

请给出准确、基于上下文的回答："""

    try:
        answer = call_model(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.3,  # 较低温度保证一致性
            max_tokens=300
        )
        return answer.strip()
    except Exception as e:
        print(f"⚠️  大模型调用失败: {e}")
        return f"无法生成回答：{str(e)}"


if __name__ == "__main__":
    demo_rag_pipeline()
