#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval_augmented_generation_demo import Document, FallbackEmbedder, InMemoryVectorStore


def test_keyword_search_matches_chinese_query_terms():
    embedder = FallbackEmbedder()
    store = InMemoryVectorStore(embedder)
    store.add_documents(
        [
            Document(
                id="doc_001",
                content="机器学习是人工智能的一个子领域，专注于让计算机从数据中学习。",
                metadata={"source": "AI基础概念"},
            ),
            Document(
                id="doc_002",
                content="上下文工程是构建智能体系统的关键技术。",
                metadata={"source": "智能体技术"},
            ),
        ]
    )

    results = store.keyword_search("什么是机器学习？", top_k=5)

    assert results
    assert results[0].document.id == "doc_001"
