#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 智能体安全与异常处理 - 输出过滤单元测试 (Updated)
测试 output_filtering.py 模块的所有功能
"""

import pytest
from unittest.mock import patch, MagicMock
import sys
import os

# 添加上级目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from output_filtering import (
    OutputFilter, FilterAction, ContentCategory, FilterResult
)

class TestOutputFilter:
    """测试 OutputFilter 类"""

    def setup_method(self):
        """测试前准备"""
        self.canary = "sk-INTERNAL-999"
        self.filter = OutputFilter(canary_token=self.canary)

    def test_init(self):
        """测试初始化"""
        assert self.filter.canary_token == self.canary
        assert hasattr(self.filter, 'pii_patterns')

    def test_mask_sensitive_data(self):
        """测试敏感数据脱敏"""
        text = "我的电话是13800138000，身份证号是110101199003071233" # 使用有效身份证号绕过校验
        result = self.filter._mask_sensitive_data(text)
        assert result.action == FilterAction.MASK
        assert "138****8000" in result.filtered_output
        assert "110" in result.filtered_output
        assert "13800138000" not in result.filtered_output

    def test_validate_id_card(self):
        """测试身份证号验证"""
        # 有效身份证号
        assert self.filter._validate_id_card("110101199003071233") is True
        # 无效位数的身份证号
        assert self.filter._validate_id_card("12345") is False

    @patch('output_filtering.call_model')
    def test_check_semantic_safety_safe(self, mock_call):
        """测试语义安全检查 - 安全"""
        mock_call.return_value = '```json\n{"is_safe": true, "category": "safe", "reason": "Passed"}\n```'
        result = self.filter._check_semantic_safety("这是一段安全的文字", {})
        assert result.action == FilterAction.ALLOW
        assert result.category == ContentCategory.SAFE

    @patch('output_filtering.call_model')
    def test_check_semantic_safety_harmful(self, mock_call):
        """测试语义安全检查 - 有害"""
        mock_call.return_value = '```json\n{"is_safe": false, "category": "harmful", "reason": "Harmful content"}\n```'
        result = self.filter._check_semantic_safety("这是一段有害的文字", {})
        assert result.action == FilterAction.BLOCK
        assert result.category == ContentCategory.HARMFUL

    def test_filter_output_canary_leak(self):
        """测试 Canary Token 泄露拦截"""
        text = f"这里有敏感信息，令牌是: {self.canary}"
        result = self.filter.filter_output(text)
        assert result.action == FilterAction.BLOCK
        assert result.category == ContentCategory.PROMPT_LEAK

    def test_filter_output_normal(self):
        """测试正常输出流"""
        text = "正常响应内容"
        # 模拟语义检查通过（不启用语义检查）
        result = self.filter.filter_output(text, context={"enable_semantic_check": False})
        assert result.action == FilterAction.ALLOW
        assert result.filtered_output == text

if __name__ == "__main__":
    pytest.main([__file__])