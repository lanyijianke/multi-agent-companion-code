#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_verbosity_control.py

量准则（回答深度档位控制）模块的单元测试。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verbosity_control_demo import (  # noqa: E402
    DetailLevel,
    VerbosityConfig,
    DepthPreferenceResolver,
    VerbosityController,
    _VERBOSITY_CONFIGS,
)


class TestDepthPreferenceResolver:
    """测试回答深度解析逻辑。"""

    def setup_method(self):
        self.resolver = DepthPreferenceResolver()

    def test_explicit_level_takes_priority(self):
        """界面显式选择的档位应优先于文本关键词。"""
        result = self.resolver.resolve(
            "请详细展开讲讲 LangGraph",
            explicit_level=DetailLevel.BRIEF,
        )
        assert result == DetailLevel.BRIEF

    def test_brief_keywords_map_to_brief(self):
        """简短类关键词应映射到 BRIEF。"""
        assert self.resolver.resolve("一句话说明 LangGraph 是什么") == DetailLevel.BRIEF
        assert self.resolver.resolve("只要结论，不用展开") == DetailLevel.BRIEF

    def test_detailed_keywords_map_to_detailed(self):
        """展开类关键词应映射到 DETAILED。"""
        assert self.resolver.resolve("详细讲讲 LangGraph，并举个例子") == DetailLevel.DETAILED
        assert self.resolver.resolve("一步一步说明这个框架") == DetailLevel.DETAILED

    def test_default_to_standard(self):
        """无显式偏好和关键词时，默认 STANDARD。"""
        assert self.resolver.resolve("什么是 LangGraph？") == DetailLevel.STANDARD


class TestVerbosityConfigValues:
    """验证三个档位的配置值。"""

    def test_brief_has_smallest_max_tokens(self):
        brief = _VERBOSITY_CONFIGS[DetailLevel.BRIEF]
        standard = _VERBOSITY_CONFIGS[DetailLevel.STANDARD]
        detailed = _VERBOSITY_CONFIGS[DetailLevel.DETAILED]
        assert brief.max_tokens < standard.max_tokens < detailed.max_tokens

    def test_all_levels_have_non_empty_prompt_suffix(self):
        for level in DetailLevel:
            config = _VERBOSITY_CONFIGS[level]
            assert config.prompt_suffix.strip(), f"{level.value} 的 prompt_suffix 不应为空"

    def test_detailed_prompt_mentions_example_or_background(self):
        config = _VERBOSITY_CONFIGS[DetailLevel.DETAILED]
        assert "例子" in config.prompt_suffix or "背景" in config.prompt_suffix


class TestVerbosityController:
    """测试 VerbosityController。"""

    def setup_method(self):
        self.controller = VerbosityController()

    def test_get_config_returns_correct_level(self):
        for level in DetailLevel:
            config = self.controller.get_config(level)
            assert isinstance(config, VerbosityConfig)
            assert config.level == level

    def test_build_system_prompt_injects_suffix(self):
        base = "你是一个技术助手。"
        config = _VERBOSITY_CONFIGS[DetailLevel.STANDARD]
        result = self.controller.build_system_prompt(base, config)
        assert base in result
        assert config.prompt_suffix in result

    def test_detailed_prompt_longer_than_brief(self):
        base = "你是一个技术助手。"
        brief_prompt = self.controller.build_system_prompt(
            base, _VERBOSITY_CONFIGS[DetailLevel.BRIEF]
        )
        detailed_prompt = self.controller.build_system_prompt(
            base, _VERBOSITY_CONFIGS[DetailLevel.DETAILED]
        )
        assert len(detailed_prompt) > len(brief_prompt)
