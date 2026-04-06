"""
内容护栏模块

提供输入护栏和输出护栏，确保内容创作的安全性和质量。

输入护栏（InputGuard）：
- 敏感话题检测
- 竞品关键词过滤
- 恶意输入拦截

输出护栏（OutputGuard）：
- 内容自检（事实性、版权、品牌一致性）
- 质量评估
- 违规内容检测
"""

from .input_guard import InputGuard
from .output_guard import OutputGuard

__all__ = ["InputGuard", "OutputGuard"]
