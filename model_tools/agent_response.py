#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用智能体响应数据结构

这是一个最基础的通用组件，为所有智能体交互提供统一的数据结构。
保持简单性和扩展性，避免过度抽象影响学习曲线。

作者：多智能体开发实战书籍
"""

from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional
import time


@dataclass
class AgentResponse:
    """
    通用智能体响应数据结构

    这个数据结构被设计为足够通用，能够适应不同的智能体交互场景：
    - 多智能体冲突解决
    - 上下文构建与压缩
    - 并行处理协调
    - 用户体验交互

    核心字段：
    - agent_id: 智能体唯一标识
    - content: 响应内容（文本、结构化数据等）
    - confidence: 置信度分数 (0.0-1.0)
    - timestamp: 响应生成时间戳

    扩展字段：
    - metadata: 灵活的扩展字段，用于存储特定场景的额外信息
      例如：authority_level, modality, processing_time等
    """

    # 核心字段
    agent_id: str
    content: Any  # 可以是str, dict, list等任意类型
    confidence: Optional[float] = None
    timestamp: Optional[float] = None

    # 扩展字段 - 使用metadata保持灵活性
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        """初始化后的处理"""
        if self.metadata is None:
            self.metadata = {}

        # 确保timestamp存在
        if self.timestamp is None:
            self.timestamp = time.time()

        # 确保confidence在合理范围内（如果提供的话）
        if self.confidence is not None:
            if not (0.0 <= self.confidence <= 1.0):
                raise ValueError(f"confidence必须在0.0-1.0之间，当前值: {self.confidence}")

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，方便序列化"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AgentResponse':
        """从字典创建实例"""
        return cls(**data)

    # 便捷属性访问方法 - 保持向后兼容性
    @property
    def answer(self) -> Any:
        """获取answer字段（兼容旧代码）"""
        return self.content

    @property
    def authority_level(self) -> Optional[int]:
        """获取权威等级"""
        return self.metadata.get('authority_level', 1)

    @authority_level.setter
    def authority_level(self, value: int):
        """设置权威等级"""
        self.metadata['authority_level'] = value

    @property
    def modality(self) -> Optional[str]:
        """获取输出模态"""
        return self.metadata.get('modality', 'text')

    @modality.setter
    def modality(self, value: str):
        """设置输出模态"""
        self.metadata['modality'] = value

    @property
    def processing_time(self) -> Optional[float]:
        """获取处理时间"""
        return self.metadata.get('processing_time')

    @processing_time.setter
    def processing_time(self, value: float):
        """设置处理时间"""
        self.metadata['processing_time'] = value

    def add_metadata(self, key: str, value: Any):
        """添加元数据"""
        if self.metadata is None:
            self.metadata = {}
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """获取元数据"""
        if self.metadata is None:
            return default
        return self.metadata.get(key, default)


# 便捷的工厂函数
def create_agent_response(
    agent_id: str,
    content: Any,
    confidence: Optional[float] = None,
    **metadata
) -> AgentResponse:
    """
    创建AgentResponse的便捷函数

    参数:
        agent_id: 智能体ID
        content: 响应内容
        confidence: 置信度（可选）
        **metadata: 其他元数据

    返回:
        AgentResponse实例
    """
    return AgentResponse(
        agent_id=agent_id,
        content=content,
        confidence=confidence,
        timestamp=time.time(),
        metadata=metadata if metadata else {}
    )


# 兼容性别名 - 帮助迁移现有代码
AgentResponseType = AgentResponse