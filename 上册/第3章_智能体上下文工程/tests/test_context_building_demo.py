#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from context_building_demo import ContextBuilder
from retrieval_augmented_generation_demo import FallbackEmbedder


def test_build_context_refreshes_last_accessed_at_for_retrieved_memory():
    builder = ContextBuilder({"general": "test"}, embedder=FallbackEmbedder())
    builder.add_user_memory("user_001", "用户喜欢使用 Python")

    memory_doc = builder.unified_store.documents[-1]
    stale_timestamp = time.time() - 86400
    memory_doc.metadata["last_accessed_at"] = stale_timestamp

    builder.build_context(
        user_message="Python",
        session_id="session_001",
        user_id="user_001",
    )

    assert memory_doc.metadata["last_accessed_at"] > stale_timestamp
