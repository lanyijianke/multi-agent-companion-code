#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试人格配置系统 (test_personality_config.py)
"""

import pytest
import os
import sys
from unittest.mock import patch

# 添加上级目录到Python路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from personality_config import (
    PersonalityConfig, DynamicResponseGenerator, PersonalityManager
)


class TestPersonalityConfig:
    """测试人格配置类"""

    def test_valid_config_creation(self):
        """测试有效配置创建"""
        config_data = {
            "name": "小智",
            "role": "技术文档分析助手",
            "core_traits": {
                "tone": "professional_friendly",
                "formality_level": 0.8,
                "verbosity": "concise",
                "empathy_level": 0.9
            },
            "communication_style": {
                "response_length": "medium"
            },
            "boundary_statements": [
                "我只能处理技术文档相关的问题"
            ]
        }

        config = PersonalityConfig(**config_data)
        assert config.name == "小智"
        assert config.core_traits["tone"] == "professional_friendly"

    def test_invalid_config_missing_field(self):
        """测试无效配置缺少字段"""
        invalid_config = {
            "name": "测试",
            "role": "测试角色",
            "core_traits": {
                "tone": "casual"
                # 缺少必需的 formality_level, verbosity, empathy_level
            },
            "communication_style": {},
            "boundary_statements": []
        }

        with pytest.raises(ValueError, match="核心特质缺少必需字段"):
            PersonalityConfig(**invalid_config)


class TestDynamicResponseGenerator:
    """测试动态响应生成器"""

    def setup_method(self):
        """测试前准备"""
        self.config = PersonalityConfig(
            name="小智",
            role="技术文档分析助手",
            core_traits={
                "tone": "professional_friendly",
                "formality_level": 0.8,
                "verbosity": "concise",
                "empathy_level": 0.9
            },
            communication_style={},
            boundary_statements=["能力边界1"]
        )

    @patch('personality_config.validate_config', return_value=True)
    def test_system_prompt_building(self, mock_validate):
        """测试系统提示词构建"""
        generator = DynamicResponseGenerator(self.config)
        prompt = generator._build_system_prompt()
        
        assert "小智" in prompt
        assert "技术文档分析助手" in prompt
        assert "专业友好" in prompt
        assert "能力边界1" in prompt

    @patch('personality_config.validate_config', return_value=True)
    @patch('personality_config.call_model')
    def test_response_generation(self, mock_call, mock_validate):
        """测试响应生成"""
        mock_call.return_value = "你好，我是小智，很高兴认识你。"
        generator = DynamicResponseGenerator(self.config)
        
        response = generator.generate_response("greeting", {"user": "test"})
        assert "小智" in response["text"]
        assert response["metadata"]["scenario"] == "greeting"


class TestPersonalityManager:
    """测试人格管理器"""

    def test_default_config(self):
        """测试默认配置加载"""
        # 即使文件不存在也会创建默认配置
        manager = PersonalityManager(config_path="/non/existent/path.json")
        assert manager.current_config.name == "小智"
        assert manager.current_config.role == "技术文档分析助手"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])