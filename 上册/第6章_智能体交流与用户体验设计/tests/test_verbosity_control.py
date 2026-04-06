#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_verbosity_control.py

量准则（自适应 Verbosity 控制）模块的单元测试。
UserExperienceTracker 使用临时目录隔离存储，不污染真实数据。
"""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from verbosity_control_demo import (
    ExperienceLevel,
    UserProfile,
    VerbosityConfig,
    UserExperienceTracker,
    VerbosityController,
    _VERBOSITY_CONFIGS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tracker(tmp_path):
    """每个测试使用独立的临时存储路径，避免测试间状态污染。"""
    storage = str(tmp_path / "profiles.json")
    return UserExperienceTracker(storage_path=storage)


# ---------------------------------------------------------------------------
# UserExperienceTracker 测试
# ---------------------------------------------------------------------------

class TestUserExperienceTracker:
    """测试经验层级追踪器的核心逻辑。"""

    def test_new_user_defaults_to_novice(self, tracker):
        """从未交互的新用户，层级应为 NOVICE。"""
        level = tracker.get_experience_level("alice")
        assert level == ExperienceLevel.NOVICE

    def test_novice_boundary_at_5(self, tracker):
        """交互 5 次仍为 NOVICE，第 6 次升为 INTERMEDIATE。"""
        profile = tracker.get_or_create_profile("bob")
        profile.interaction_count = 5
        assert tracker.get_experience_level("bob") == ExperienceLevel.NOVICE

        profile.interaction_count = 6
        assert tracker.get_experience_level("bob") == ExperienceLevel.INTERMEDIATE

    def test_intermediate_boundary_at_20(self, tracker):
        """交互 20 次仍为 INTERMEDIATE，第 21 次升为 EXPERT。"""
        profile = tracker.get_or_create_profile("carol")
        profile.interaction_count = 20
        assert tracker.get_experience_level("carol") == ExperienceLevel.INTERMEDIATE

        profile.interaction_count = 21
        assert tracker.get_experience_level("carol") == ExperienceLevel.EXPERT

    def test_expert_level_threshold(self, tracker):
        """超过 21 次交互应为 EXPERT。"""
        profile = tracker.get_or_create_profile("dave")
        profile.interaction_count = 100
        assert tracker.get_experience_level("dave") == ExperienceLevel.EXPERT

    def test_record_interaction_increments_count(self, tracker):
        """record_interaction 应将 interaction_count 递增 1。"""
        tracker.record_interaction("eve")
        tracker.record_interaction("eve")
        profile = tracker.get_or_create_profile("eve")
        assert profile.interaction_count == 2

    def test_persistence_survives_reload(self, tmp_path):
        """record_interaction 后重新加载 tracker，数据应持久化。"""
        storage = str(tmp_path / "profiles.json")
        t1 = UserExperienceTracker(storage_path=storage)
        for _ in range(10):
            t1.record_interaction("frank")

        # 重新加载
        t2 = UserExperienceTracker(storage_path=storage)
        profile = t2.get_or_create_profile("frank")
        assert profile.interaction_count == 10
        assert t2.get_experience_level("frank") == ExperienceLevel.INTERMEDIATE

    def test_multiple_users_are_independent(self, tracker):
        """不同用户的交互次数应彼此独立，不互相影响。"""
        p1 = tracker.get_or_create_profile("user_a")
        p1.interaction_count = 3   # NOVICE

        p2 = tracker.get_or_create_profile("user_b")
        p2.interaction_count = 25  # EXPERT

        assert tracker.get_experience_level("user_a") == ExperienceLevel.NOVICE
        assert tracker.get_experience_level("user_b") == ExperienceLevel.EXPERT


# ---------------------------------------------------------------------------
# VerbosityConfig 配置正确性测试
# ---------------------------------------------------------------------------

class TestVerbosityConfigValues:
    """验证三个层级的 VerbosityConfig 配置值符合预期。"""

    def test_novice_has_highest_max_tokens(self):
        """新手层级应有最大的 max_tokens（信息最丰富）。"""
        novice = _VERBOSITY_CONFIGS[ExperienceLevel.NOVICE]
        intermediate = _VERBOSITY_CONFIGS[ExperienceLevel.INTERMEDIATE]
        expert = _VERBOSITY_CONFIGS[ExperienceLevel.EXPERT]
        assert novice.max_tokens > intermediate.max_tokens > expert.max_tokens

    def test_novice_includes_examples_and_background(self):
        """新手配置应要求示例和背景知识铺垫。"""
        config = _VERBOSITY_CONFIGS[ExperienceLevel.NOVICE]
        assert config.include_examples is True
        assert config.include_background is True

    def test_expert_excludes_examples_and_background(self):
        """专家配置不需要示例和背景铺垫。"""
        config = _VERBOSITY_CONFIGS[ExperienceLevel.EXPERT]
        assert config.include_examples is False
        assert config.include_background is False

    def test_all_levels_have_non_empty_prompt_suffix(self):
        """三个层级都应有非空的 prompt_suffix。"""
        for level in ExperienceLevel:
            config = _VERBOSITY_CONFIGS[level]
            assert config.prompt_suffix.strip(), f"{level.value} 的 prompt_suffix 不应为空"


# ---------------------------------------------------------------------------
# VerbosityController 测试
# ---------------------------------------------------------------------------

class TestVerbosityController:
    """测试 VerbosityController 的配置获取与 prompt 注入逻辑。"""

    def setup_method(self):
        self.controller = VerbosityController()

    def test_get_config_returns_correct_level(self):
        """get_config 应返回与传入 level 对应的 VerbosityConfig。"""
        for level in ExperienceLevel:
            config = self.controller.get_config(level)
            assert config.level == level

    def test_build_system_prompt_injects_suffix(self):
        """build_system_prompt 应将 verbosity 指令追加到 base_prompt 末尾。"""
        base = "你是一个技术助手。"
        config = _VERBOSITY_CONFIGS[ExperienceLevel.NOVICE]
        result = self.controller.build_system_prompt(base, config)

        assert base in result
        assert config.prompt_suffix in result

    def test_novice_prompt_is_longer_than_expert(self):
        """新手的 system prompt 应比专家的更长（含更多指令）。"""
        base = "你是一个技术助手。"
        novice_prompt = self.controller.build_system_prompt(
            base, _VERBOSITY_CONFIGS[ExperienceLevel.NOVICE]
        )
        expert_prompt = self.controller.build_system_prompt(
            base, _VERBOSITY_CONFIGS[ExperienceLevel.EXPERT]
        )
        assert len(novice_prompt) > len(expert_prompt)

    def test_prompt_suffix_keyword_for_expert(self):
        """专家的 prompt_suffix 应含有「极简」或「结论」等关键词。"""
        config = _VERBOSITY_CONFIGS[ExperienceLevel.EXPERT]
        assert "极简" in config.prompt_suffix or "结论" in config.prompt_suffix
