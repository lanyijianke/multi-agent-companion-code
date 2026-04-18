#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试意图澄清系统 (test_intent_clarification.py)
"""

import pytest
import sys
import os
import json
from unittest.mock import patch

# 添加上级目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from intent_clarification import (
    IntentType, IntentClarificationSystem
)


class TestIntentClarificationSystem:
    """测试意图澄清系统"""

    def setup_method(self):
        """测试前准备"""
        # patch 模块内本地引用，避免依赖外部配置文件存在
        with patch('intent_clarification.validate_config', return_value=True):
            self.system = IntentClarificationSystem()

    @patch('intent_clarification.call_model')
    def test_clear_intent_execution(self, mock_call):
        """测试意图明确且直接执行"""
        # 模拟 大模型 返回明确意图结果
        mock_call.return_value = json.dumps({
            "intent": "weather_query",
            "is_ambiguous": False,
            "entities": {"location": "北京"}
        })

        result = self.system.process_query("今天北京天气")
        assert result["decision"] == "execute"
        assert result["intent"] == "weather_query"
        assert "北京" in result["response"]

    @patch('intent_clarification.call_model')
    def test_ambiguous_intent_clarification(self, mock_call):
        """测试意图模糊需要澄清"""
        # 模拟 大模型 返回模糊意图结果
        mock_call.return_value = json.dumps({
            "intent": "product_search",
            "is_ambiguous": True,
            "entities": {}
        })

        result = self.system.process_query("我想买那个")
        assert result["decision"] == "clarify"
        assert "需要进一步澄清" in result["response"]

    @patch('intent_clarification.call_model')
    def test_unclear_intent_fallback(self, mock_call):
        """测试无法识别进入兜底"""
        # 模拟 大模型 返回无法识别的结果
        mock_call.return_value = json.dumps({
            "intent": "unclear",
            "is_ambiguous": True,
            "entities": {}
        })

        result = self.system.process_query("xyz789")
        assert result["decision"] == "fallback"
        assert "无法准确理解" in result["response"]

    @patch('intent_clarification.call_model')
    def test_clear_high_risk_requires_confirmation(self, mock_call):
        """测试高风险且已识别意图时，应触发二次确认（confirm）。"""
        mock_call.return_value = json.dumps({
            "intent": "refund_request",
            "is_ambiguous": False,
            "entities": {"request": "退款"}
        })

        result = self.system.process_query("帮我直接操作账户")
        assert result["decision"] == "confirm", (
            "高风险且意图清晰时，应要求二次确认而非直接执行"
        )
        assert result["risk_level"] == "high"

    @patch('intent_clarification.call_model')
    def test_unclear_non_ambiguous_still_falls_back(self, mock_call):
        """UNCLEAR 代表未识别意图，即使标记非模糊也应兜底。"""
        mock_call.return_value = json.dumps({
            "intent": "unclear",
            "is_ambiguous": False,
            "entities": {}
        })

        result = self.system.process_query("帮我直接操作账户")
        assert result["decision"] == "fallback"
        assert "无法准确理解" in result["response"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
