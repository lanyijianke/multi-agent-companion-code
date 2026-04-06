#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 - 04_量准则与渐进式引导演示

演示"信息量适当"的工程实现，包含：
- 用户经验层级追踪（新手 / 进阶 / 专家）
- 基于层级的 Verbosity 配置（max_tokens / prompt_suffix）
- 同一问题对三类用户的回答对比

核心思路：
    信息量"刚刚好"不靠人工判断，而是通过追踪用户的交互次数，
    将其映射到经验层级，再把层级翻译为具体的 prompt 指令注入给
    大模型——量准则的落地因此变成了可测、可观察的工程行为。
"""

import json
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Optional

try:
    from model_tools import validate_config, call_model
except ImportError:
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    companion_root = os.path.dirname(os.path.dirname(current_dir))
    if companion_root not in sys.path:
        sys.path.append(companion_root)
    from model_tools import validate_config, call_model


# ---------------------------------------------------------------------------
# 枚举 & 数据结构
# ---------------------------------------------------------------------------

class ExperienceLevel(Enum):
    """用户经验层级

    基于累计交互次数划分，与 6.2 节"渐进式引导"框架对齐：
        NOVICE       1–5 次   新手，需要背景知识 + 具体示例
        INTERMEDIATE 6–20 次  进阶，直接讲要点
        EXPERT       21+ 次   专家，只给结论和关键点
    """
    NOVICE = "novice"
    INTERMEDIATE = "intermediate"
    EXPERT = "expert"


@dataclass
class UserProfile:
    """用户画像（用于经验层级追踪）"""
    user_id: str
    interaction_count: int = 0
    last_seen: float = field(default_factory=time.time)


@dataclass
class VerbosityConfig:
    """某个经验层级对应的 Verbosity 配置"""
    level: ExperienceLevel
    max_tokens: int           # 控制回答最大长度
    include_examples: bool    # 是否要求举例
    include_background: bool  # 是否要求铺垫背景知识
    prompt_suffix: str        # 注入 system prompt 的表达风格指令


# 三个层级的具体配置
_VERBOSITY_CONFIGS: Dict[ExperienceLevel, VerbosityConfig] = {
    ExperienceLevel.NOVICE: VerbosityConfig(
        level=ExperienceLevel.NOVICE,
        max_tokens=800,
        include_examples=True,
        include_background=True,
        prompt_suffix=(
            "请提供详细解释，先铺垫必要的背景知识，再给出具体示例，"
            "避免使用专业缩写，语气亲切。"
        ),
    ),
    ExperienceLevel.INTERMEDIATE: VerbosityConfig(
        level=ExperienceLevel.INTERMEDIATE,
        max_tokens=500,
        include_examples=False,
        include_background=False,
        prompt_suffix=(
            "假设用户有相关基础，直接讲核心要点，可以使用行业术语，"
            "不需要从头解释基础概念。"
        ),
    ),
    ExperienceLevel.EXPERT: VerbosityConfig(
        level=ExperienceLevel.EXPERT,
        max_tokens=300,
        include_examples=False,
        include_background=False,
        prompt_suffix=(
            "极简回答，只给结论和关键点，不需要解释，"
            "专家读者会自行推导细节。"
        ),
    ),
}


# ---------------------------------------------------------------------------
# 经验层级追踪器
# ---------------------------------------------------------------------------

class UserExperienceTracker:
    """用户经验层级追踪器

    用 JSON 文件做轻量持久化，记录每个用户的累计交互次数，
    并据此判断其所处的经验层级。
    """

    def __init__(self, storage_path: Optional[str] = None):
        if storage_path is None:
            storage_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "user_profiles.json"
            )
        self.storage_path = storage_path
        self._profiles: Dict[str, UserProfile] = self._load()

    def get_or_create_profile(self, user_id: str) -> UserProfile:
        """获取或初始化用户画像。"""
        if user_id not in self._profiles:
            self._profiles[user_id] = UserProfile(user_id=user_id)
        return self._profiles[user_id]

    def record_interaction(self, user_id: str) -> None:
        """记录一次交互，更新 interaction_count 并持久化。"""
        profile = self.get_or_create_profile(user_id)
        profile.interaction_count += 1
        profile.last_seen = time.time()
        self._save()

    def get_experience_level(self, user_id: str) -> ExperienceLevel:
        """根据交互次数映射到经验层级。

        阈值与 6.2 节渐进式引导框架保持一致：
            1–5 次   → NOVICE
            6–20 次  → INTERMEDIATE
            21+ 次   → EXPERT
        """
        profile = self.get_or_create_profile(user_id)
        count = profile.interaction_count
        if count <= 5:
            return ExperienceLevel.NOVICE
        elif count <= 20:
            return ExperienceLevel.INTERMEDIATE
        else:
            return ExperienceLevel.EXPERT

    def _load(self) -> Dict[str, UserProfile]:
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                return {
                    uid: UserProfile(**data)
                    for uid, data in raw.items()
                }
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        data = {
            uid: {
                "user_id": p.user_id,
                "interaction_count": p.interaction_count,
                "last_seen": p.last_seen,
            }
            for uid, p in self._profiles.items()
        }
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Verbosity 控制器
# ---------------------------------------------------------------------------

class VerbosityController:
    """Verbosity 控制器

    根据用户经验层级返回对应的 VerbosityConfig，
    并提供将 verbosity 指令注入 system prompt 的工具方法。
    """

    def get_config(self, level: ExperienceLevel) -> VerbosityConfig:
        return _VERBOSITY_CONFIGS[level]

    def build_system_prompt(self, base_prompt: str, config: VerbosityConfig) -> str:
        """将 verbosity 风格指令追加到 base_prompt 末尾。"""
        return f"{base_prompt}\n\n表达风格要求：{config.prompt_suffix}"


# ---------------------------------------------------------------------------
# 演示
# ---------------------------------------------------------------------------

def interactive_demo():
    """用同一个问题对三类用户生成回答，直观对比信息量差异。"""
    print("=== 量准则：自适应 Verbosity 控制演示 ===\n")
    print("核心机制：interaction_count → ExperienceLevel → VerbosityConfig → prompt_suffix\n")

    if not validate_config() and not validate_config("openai"):
        print("错误：LLM API 不可用，请检查 model_configs.json 中的配置")
        return

    tracker = UserExperienceTracker()
    controller = VerbosityController()

    # 三类用户（模拟不同的交互次数）
    users = [
        ("user_novice",       3,  "新手用户（交互 3 次）"),
        ("user_intermediate", 12, "进阶用户（交互 12 次）"),
        ("user_expert",       35, "专家用户（交互 35 次）"),
    ]

    # 初始化模拟用户
    for uid, count, _ in users:
        profile = tracker.get_or_create_profile(uid)
        profile.interaction_count = count

    # 同一个问题
    question = "什么是 LangGraph，它解决了什么问题？"
    base_system_prompt = "你是一个多智能体系统领域的技术助手，请回答用户的问题。"

    print(f"问题：{question}\n")

    for uid, _, label in users:
        level = tracker.get_experience_level(uid)
        config = controller.get_config(level)
        system_prompt = controller.build_system_prompt(base_system_prompt, config)

        print(f"{'─' * 55}")
        print(f"【{label}】层级：{level.value} | max_tokens：{config.max_tokens}")
        print(f"prompt 指令：{config.prompt_suffix[:40]}…\n")

        answer = call_model(
            prompt=question,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=config.max_tokens,
        )

        # 统计字数（近似 token 数参考）
        char_count = len(answer)
        print(f"回答（约 {char_count} 字）：\n{answer}\n")

    print("=== 演示完成 ===")
    print("\n观察要点：相同问题，三类用户收到了不同详细程度的回答——")
    print("新手：有背景铺垫 + 示例；进阶：直接要点；专家：极简结论。")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="量准则：自适应 Verbosity 控制演示")
    parser.add_argument("--user-id", type=str, default=None, help="指定用户 ID")
    parser.add_argument("--count", type=int, default=1, help="模拟的交互次数")
    parser.add_argument("--query", type=str, default=None, help="测试问题")
    args = parser.parse_args()

    if args.user_id and args.query:
        if not validate_config() and not validate_config("openai"):
            print("错误：LLM API 不可用")
            return

        tracker = UserExperienceTracker()
        profile = tracker.get_or_create_profile(args.user_id)
        profile.interaction_count = args.count

        controller = VerbosityController()
        level = tracker.get_experience_level(args.user_id)
        config = controller.get_config(level)
        base = "你是一个多智能体系统领域的技术助手，请回答用户的问题。"
        system_prompt = controller.build_system_prompt(base, config)

        print(f"用户层级：{level.value}（交互 {args.count} 次）")
        print(f"max_tokens：{config.max_tokens}\n")

        answer = call_model(
            prompt=args.query,
            system_prompt=system_prompt,
            temperature=0.3,
            max_tokens=config.max_tokens,
        )
        print(answer)
    else:
        interactive_demo()


if __name__ == "__main__":
    main()
