#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第3章 智能体上下文工程 - 上下文压缩技术测试

测试 context_compression_demo.py 中的核心功能。
"""

import pytest
import sys
import os
from unittest.mock import patch, MagicMock

# 添加父目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from context_compression_demo import (
    CompressionType, CompressionResult,
    ExtractiveCompressor, AbstractiveCompressor,
    LLMLinguaCompressor, AdaptiveContextCompressor
)


class TestCompressionResult:
    """测试CompressionResult数据结构"""

    def test_compression_result_properties(self):
        """测试压缩结果属性计算"""
        result = CompressionResult(
            original_text="原始文本内容",
            compressed_text="压缩后",
            compression_type=CompressionType.EXTRACTIVE,
            original_tokens=100,
            compressed_tokens=50,
            compression_ratio=0.5
        )

        assert result.tokens_saved == 50
        assert result.savings_percentage == 50.0

    def test_compression_result_zero_tokens(self):
        """测试零token情况"""
        result = CompressionResult(
            original_text="",
            compressed_text="",
            compression_type=CompressionType.EXTRACTIVE,
            original_tokens=0,
            compressed_tokens=0,
            compression_ratio=1.0
        )

        assert result.tokens_saved == 0
        assert result.savings_percentage == 0.0


class TestExtractiveCompressor:
    """测试提取式压缩器"""

    def setup_method(self):
        """测试前设置"""
        self.compressor = ExtractiveCompressor()

    def test_compress_basic(self):
        """测试基本压缩"""
        text = "这是第一句话。这是第二句话。这是第三句话。"
        result = self.compressor.compress(text, target_ratio=0.6)

        assert result.compression_type == CompressionType.EXTRACTIVE
        assert result.original_tokens > 0
        assert result.compression_ratio <= 1.0

    def test_compress_with_important_keywords(self):
        """测试包含重要关键词的压缩"""
        text = """
        核心概念是最重要的。这是一些普通的描述内容。
        首先我们需要理解基础。然后是一些补充说明。
        最后的结论是关键的。还有一些其他内容。
        """
        result = self.compressor.compress(text, target_ratio=0.5)

        # 包含重要关键词的句子应该被优先保留
        assert "核心" in result.compressed_text or "关键" in result.compressed_text or "首先" in result.compressed_text

    def test_compress_empty_text(self):
        """测试空文本压缩"""
        result = self.compressor.compress("", target_ratio=0.5)

        assert result.compressed_text == ""
        assert result.compression_ratio == 1.0

    def test_split_sentences(self):
        """测试分句功能"""
        text = "第一句。第二句！第三句？"
        sentences = self.compressor._split_sentences(text)

        assert len(sentences) == 3

    def test_score_sentence(self):
        """测试句子评分"""
        # 首句应该得分更高
        score1 = self.compressor._score_sentence("核心概念", 0, 5)
        score2 = self.compressor._score_sentence("普通内容", 2, 5)

        assert score1 > score2


class TestAbstractiveCompressor:
    """测试抽象式压缩器"""

    def setup_method(self):
        """测试前设置"""
        self.compressor = AbstractiveCompressor()

    @patch('context_compression_demo.call_model')
    def test_compress_with_model(self, mock_call_model):
        """测试使用大模型压缩"""
        mock_call_model.return_value = "压缩后的摘要内容"

        text = "这是一段需要压缩的长文本。包含多个句子。还有更多内容。"
        result = self.compressor.compress(text, target_ratio=0.5)

        assert result.compression_type == CompressionType.ABSTRACTIVE
        assert result.metadata.get("model_used", False)
        assert "压缩后的摘要" in result.compressed_text

    @patch('context_compression_demo.call_model')
    def test_compress_fallback(self, mock_call_model):
        """测试模型失败时的回退"""
        mock_call_model.side_effect = Exception("API调用失败")

        text = "这是一段需要压缩的长文本。包含多个句子。还有更多内容。"
        result = self.compressor.compress(text, target_ratio=0.5)

        assert result.metadata.get("fallback", False)
        assert result.compressed_text != ""


class TestLLMLinguaCompressor:
    """测试LLMLingua压缩器"""

    def test_init_without_library(self):
        """测试未安装llmlingua时的初始化"""
        compressor = LLMLinguaCompressor()

        # 如果未安装llmlingua，应该有初始化错误
        if not compressor.is_available:
            assert compressor._init_error is not None

    def test_compress_fallback(self):
        """测试回退压缩"""
        compressor = LLMLinguaCompressor()

        text = "这是测试文本。用于测试压缩功能。"
        result = compressor.compress(text, target_ratio=0.5)

        # 无论llmlingua是否可用，都应该返回结果
        assert result is not None
        assert result.compressed_text != ""

    def test_extract_important_tokens(self):
        """测试重要词汇提取"""
        compressor = LLMLinguaCompressor()

        text = "TestAgent系统和另一个TestModel用于智能体开发"
        tokens = compressor._extract_important_tokens(text)

        # 应该提取出技术术语
        assert isinstance(tokens, list)


class TestAdaptiveContextCompressor:
    """测试自适应压缩器"""

    def setup_method(self):
        """测试前设置"""
        self.compressor = AdaptiveContextCompressor()

    def test_detect_code_content(self):
        """测试代码内容检测"""
        code_text = """
        def hello_world():
            print("Hello, World!")

        class MyClass:
            def __init__(self):
                pass
        """
        detected = self.compressor._detect_content_type(code_text)
        assert detected == "code"

    def test_detect_conversation_content(self):
        """测试对话内容检测"""
        conv_text = """
        user: 你好
        assistant: 你好！有什么可以帮助你的？
        user: 我想了解机器学习
        assistant: 机器学习是...
        """
        detected = self.compressor._detect_content_type(conv_text)
        assert detected == "conversation"

    def test_detect_document_content(self):
        """测试文档内容检测"""
        doc_text = """
        上下文工程是一项重要的技术。它涉及信息的管理和组织。
        在现代AI系统中，上下文管理变得越来越关键。
        """
        detected = self.compressor._detect_content_type(doc_text)
        assert detected == "document"

    @patch('context_compression_demo.call_model')
    def test_adaptive_compression(self, mock_call_model):
        """测试自适应压缩"""
        mock_call_model.return_value = "压缩结果"

        # 测试不同类型的文本
        texts = {
            "code": "def test(): pass\nclass A: pass",
            "conversation": "user: 你好\nassistant: 你好",
            "document": "这是一段普通的文档内容。包含多个句子。"
        }

        for content_type, text in texts.items():
            result = self.compressor.compress(text, target_ratio=0.5)
            assert result is not None
            assert "adaptive_strategy" in result.metadata


class TestIntegration:
    """集成测试"""

    @patch('context_compression_demo.call_model')
    def test_compression_comparison(self, mock_call_model):
        """测试不同压缩器的对比"""
        mock_call_model.return_value = "压缩后的摘要"

        text = """
        上下文工程是构建现代AI智能体系统的核心技术。
        它涉及信息的收集、组织、压缩和检索等多个关键环节。
        首先，系统需要从多个来源收集信息。
        其次，这些信息需要按照重要性进行组织。
        最后，系统需要能够快速检索相关上下文。
        """

        extractive = ExtractiveCompressor()
        abstractive = AbstractiveCompressor()
        adaptive = AdaptiveContextCompressor()

        results = {
            "extractive": extractive.compress(text, 0.5),
            "abstractive": abstractive.compress(text, 0.5),
            "adaptive": adaptive.compress(text, 0.5)
        }

        for name, result in results.items():
            assert result.original_tokens > 0
            assert result.compressed_tokens > 0
            assert result.compression_ratio <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
