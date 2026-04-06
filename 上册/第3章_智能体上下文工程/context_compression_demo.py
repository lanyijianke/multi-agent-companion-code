#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第3章 智能体上下文工程 - 上下文压缩技术演示

本示例演示书中描述的上下文压缩技术，包括：
- 渐进式压缩：按时间距离对对话历史分层处理
- 提取式压缩：从原文中提取关键句子
- 抽象式压缩：用大模型重新表达
- LLMLingua压缩：基于微软LLMLingua-2的专业提示词压缩

技术参考：
- Microsoft LLMLingua-2: 可实现2x-20x压缩率
- 已集成到LangChain和LlamaIndex

环境变量配置:
- model_configs.json 中的 API 密钥配置 (必需)

可选依赖:
- llmlingua: pip install llmlingua (用于专业级提示词压缩)
"""

import sys
import os
import time
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

# 添加父目录的父目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from model_tools.env_manager import env_manager, validate_config
from model_tools.model_client import call_model


# ============================================================================
# 数据结构定义
# ============================================================================

class CompressionType(Enum):
    """压缩类型枚举"""
    EXTRACTIVE = "extractive"    # 提取式：保留原文关键句
    ABSTRACTIVE = "abstractive"  # 抽象式：重新表达
    LLMLINGUA = "llmlingua"      # LLMLingua专业压缩
    ADAPTIVE = "adaptive"        # 自适应：根据内容自动选择


@dataclass
class CompressionResult:
    """压缩结果数据结构"""
    original_text: str
    compressed_text: str
    compression_type: CompressionType
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: float = 0.0

    @property
    def tokens_saved(self) -> int:
        """节省的token数量"""
        return self.original_tokens - self.compressed_tokens

    @property
    def savings_percentage(self) -> float:
        """节省百分比"""
        if self.original_tokens == 0:
            return 0.0
        return (self.tokens_saved / self.original_tokens) * 100


# ============================================================================
# 压缩器基类
# ============================================================================

class BaseCompressor(ABC):
    """压缩器基类"""

    @abstractmethod
    def compress(self, text: str, target_ratio: float = 0.5) -> CompressionResult:
        """压缩文本

        参数:
            text: 原始文本
            target_ratio: 目标压缩比（压缩后/原始）

        返回:
            压缩结果
        """
        pass

    def _estimate_tokens(self, text: str) -> int:
        """估算token数量"""
        chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
        english_words = len(text.split()) - chinese_chars
        return int(chinese_chars * 1.5 + max(english_words, 0))


# ============================================================================
# 提取式压缩器
# ============================================================================

class ExtractiveCompressor(BaseCompressor):
    """提取式压缩器

    从原文中提取最关键的句子和段落，删除次要内容。
    适合处理技术文档、政策文件等结构化文本。

    特点：
    - 保持原意不变
    - 基于句子重要性得分进行筛选
    - 适用于需要保留准确表述的场景
    """

    def __init__(self):
        # 重要性关键词权重
        self.importance_keywords = {
            "核心": 3, "关键": 3, "重要": 3, "必须": 3,
            "首先": 2, "其次": 2, "最后": 2,
            "总结": 2, "结论": 2, "建议": 2,
            "注意": 2, "警告": 2,
        }

    def compress(self, text: str, target_ratio: float = 0.5) -> CompressionResult:
        """提取式压缩"""
        start_time = time.time()

        # 分句
        sentences = self._split_sentences(text)

        if not sentences:
            return self._create_empty_result(text, CompressionType.EXTRACTIVE)

        # 计算每句的重要性得分
        scored_sentences = [(s, self._score_sentence(s, i, len(sentences)))
                           for i, s in enumerate(sentences)]

        # 按得分排序
        scored_sentences.sort(key=lambda x: x[1], reverse=True)

        # 选择top句子直到达到目标比例
        original_tokens = self._estimate_tokens(text)
        target_tokens = int(original_tokens * target_ratio)

        selected_sentences = []
        current_tokens = 0

        for sentence, score in scored_sentences:
            sentence_tokens = self._estimate_tokens(sentence)
            if current_tokens + sentence_tokens <= target_tokens:
                selected_sentences.append((sentence, score))
                current_tokens += sentence_tokens

        # 按原文顺序重新排列
        original_order = {s: i for i, s in enumerate(sentences)}
        selected_sentences.sort(key=lambda x: original_order.get(x[0], 0))

        compressed_text = "".join([s for s, _ in selected_sentences])
        compressed_tokens = self._estimate_tokens(compressed_text)

        return CompressionResult(
            original_text=text,
            compressed_text=compressed_text,
            compression_type=CompressionType.EXTRACTIVE,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            compression_ratio=compressed_tokens / original_tokens if original_tokens > 0 else 1.0,
            metadata={
                "sentences_total": len(sentences),
                "sentences_selected": len(selected_sentences),
                "method": "importance_scoring"
            },
            processing_time=time.time() - start_time
        )

    def _split_sentences(self, text: str) -> List[str]:
        """分句"""
        # 支持中英文标点
        pattern = r'([。！？\.!?]+)'
        parts = re.split(pattern, text)

        sentences = []
        for i in range(0, len(parts) - 1, 2):
            sentence = parts[i] + (parts[i+1] if i+1 < len(parts) else '')
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)

        # 处理最后一部分
        if len(parts) % 2 == 1 and parts[-1].strip():
            sentences.append(parts[-1].strip())

        return sentences

    def _score_sentence(self, sentence: str, position: int, total: int) -> float:
        """计算句子重要性得分"""
        score = 0.0

        # 位置得分（首尾段落更重要）
        if position == 0:
            score += 2.0
        elif position == total - 1:
            score += 1.5
        elif position < total * 0.2:
            score += 1.0

        # 关键词得分
        for keyword, weight in self.importance_keywords.items():
            if keyword in sentence:
                score += weight

        # 长度得分（适中长度的句子更可能包含完整信息）
        length = len(sentence)
        if 20 <= length <= 100:
            score += 1.0

        return score

    def _create_empty_result(self, text: str, compression_type: CompressionType) -> CompressionResult:
        """创建空结果"""
        tokens = self._estimate_tokens(text)
        return CompressionResult(
            original_text=text,
            compressed_text=text,
            compression_type=compression_type,
            original_tokens=tokens,
            compressed_tokens=tokens,
            compression_ratio=1.0
        )


# ============================================================================
# 抽象式压缩器
# ============================================================================

class AbstractiveCompressor(BaseCompressor):
    """抽象式压缩器

    让大模型理解原文后用更简洁的方式重新表达。
    压缩率可达50%以上，但可能丢失一些细节。

    特点：
    - 语义层面的压缩
    - 可以改进表达方式
    - 适用于对话历史、长篇叙述等
    """

    def __init__(self, model_config: Optional[Dict] = None):
        self.model_config = model_config or {}

    def compress(self, text: str, target_ratio: float = 0.5) -> CompressionResult:
        """抽象式压缩"""
        start_time = time.time()

        original_tokens = self._estimate_tokens(text)
        target_tokens = int(original_tokens * target_ratio)

        # 构建压缩提示词
        system_prompt = """你是一个专业的文本压缩专家。请将给定的文本压缩为更简洁的版本。

压缩要求：
1. 保留核心信息和关键结论
2. 删除冗余表达和次要细节
3. 使用简洁准确的语言
4. 保持逻辑连贯性
5. 不要添加原文没有的信息
6. 严格控制输出长度：压缩后的文本不得少于原文长度的30%，也不得超过原文长度的70%"""

        user_prompt = f"""请将以下文本压缩到约{int(target_tokens/1.5)}个中文字符（原文约{int(original_tokens/1.5)}个中文字符）。

重要：压缩后必须保留原文至少30%的内容，请务必充分展开，不要过度省略。

原文：
{text}

压缩后的文本："""

        try:
            compressed_text = call_model(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=target_tokens + 100
            ).strip()

            compressed_tokens = self._estimate_tokens(compressed_text)

            # 安全兜底：如果模型压缩过度（< 目标的60%），回退到提取式
            if compressed_tokens < target_tokens * 0.6:
                print(f"⚠️  模型压缩过度（{compressed_tokens} < {int(target_tokens*0.6)}），回退到提取式压缩")
                return self._fallback_to_extractive(text, target_ratio, start_time)

            return CompressionResult(
                original_text=text,
                compressed_text=compressed_text,
                compression_type=CompressionType.ABSTRACTIVE,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                compression_ratio=compressed_tokens / original_tokens if original_tokens > 0 else 1.0,
                metadata={
                    "model_used": True,
                    "target_tokens": target_tokens,
                    "method": "llm_summarization"
                },
                processing_time=time.time() - start_time
            )

        except Exception as e:
            print(f"⚠️  大模型压缩失败: {e}")
            # 回退到提取式压缩
            return self._fallback_compress(text, target_ratio, start_time)

    def _fallback_to_extractive(self, text: str, target_ratio: float, start_time: float) -> CompressionResult:
        """模型压缩过度时回退到提取式压缩"""
        extractive = ExtractiveCompressor()
        result = extractive.compress(text, target_ratio)
        result.compression_type = CompressionType.ABSTRACTIVE
        result.metadata["model_used"] = True
        result.metadata["over_compressed"] = True
        result.metadata["fallback_method"] = "extractive"
        result.processing_time = time.time() - start_time
        return result

    def _fallback_compress(self, text: str, target_ratio: float, start_time: float) -> CompressionResult:
        """回退压缩策略"""
        original_tokens = self._estimate_tokens(text)

        # 简单的截断策略
        target_length = int(len(text) * target_ratio)
        compressed_text = text[:target_length]

        # 尝试在句子边界截断
        last_period = max(
            compressed_text.rfind('。'),
            compressed_text.rfind('.'),
            compressed_text.rfind('！'),
            compressed_text.rfind('？')
        )
        if last_period > target_length * 0.5:
            compressed_text = compressed_text[:last_period + 1]

        compressed_tokens = self._estimate_tokens(compressed_text)

        return CompressionResult(
            original_text=text,
            compressed_text=compressed_text,
            compression_type=CompressionType.ABSTRACTIVE,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            compression_ratio=compressed_tokens / original_tokens if original_tokens > 0 else 1.0,
            metadata={
                "model_used": False,
                "fallback": True,
                "method": "truncation"
            },
            processing_time=time.time() - start_time
        )


# ============================================================================
# LLMLingua压缩器
# ============================================================================

class LLMLinguaCompressor(BaseCompressor):
    """基于LLMLingua-2的专业提示词压缩器

    LLMLingua-2是微软开发的先进提示词压缩技术：
    - 将压缩重新定义为token分类问题
    - 使用轻量级双向Transformer编码器
    - 可实现2x-20x压缩率
    - 比传统方法快3-6倍

    使用方法：
    1. pip install llmlingua
    2. 创建LLMLinguaCompressor实例
    3. 调用compress方法

    如果未安装llmlingua，将自动回退到提取式压缩。
    """

    def __init__(self):
        self._compressor = None
        self._init_error = None
        self._try_init_llmlingua()

    def _try_init_llmlingua(self):
        """尝试初始化LLMLingua"""
        try:
            from llmlingua import PromptCompressor
            self._compressor = PromptCompressor(
                model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                use_llmlingua2=True,
                device_map="cpu"  # 使用CPU以兼容更多环境
            )
        except ImportError:
            self._init_error = "llmlingua未安装 (pip install llmlingua)"
        except Exception as e:
            self._init_error = f"LLMLingua初始化失败: {e}"

    @property
    def is_available(self) -> bool:
        """检查LLMLingua是否可用"""
        return self._compressor is not None

    def compress(self, text: str, target_ratio: float = 0.5) -> CompressionResult:
        """LLMLingua压缩"""
        start_time = time.time()
        original_tokens = self._estimate_tokens(text)

        if not self.is_available:
            print(f"⚠️  {self._init_error}")
            print("    将使用回退压缩策略...")
            return self._fallback_compress(text, target_ratio, start_time)

        try:
            # 使用LLMLingua-2进行压缩
            result = self._compressor.compress_prompt(
                context=[text],
                rate=target_ratio,
                force_tokens=self._extract_important_tokens(text),
                drop_consecutive=True
            )

            compressed_text = result.get("compressed_prompt", text)
            compressed_tokens = self._estimate_tokens(compressed_text)

            return CompressionResult(
                original_text=text,
                compressed_text=compressed_text,
                compression_type=CompressionType.LLMLINGUA,
                original_tokens=original_tokens,
                compressed_tokens=compressed_tokens,
                compression_ratio=compressed_tokens / original_tokens if original_tokens > 0 else 1.0,
                metadata={
                    "llmlingua_available": True,
                    "origin_tokens": result.get("origin_tokens", original_tokens),
                    "compressed_tokens": result.get("compressed_tokens", compressed_tokens),
                    "method": "llmlingua2"
                },
                processing_time=time.time() - start_time
            )

        except Exception as e:
            print(f"⚠️  LLMLingua压缩失败: {e}")
            return self._fallback_compress(text, target_ratio, start_time)

    def _extract_important_tokens(self, text: str) -> List[str]:
        """提取需要强制保留的重要词汇"""
        important_patterns = [
            r'[A-Z][a-zA-Z]+(?:Agent|System|Model)',  # 技术术语
            r'[\u4e00-\u9fff]{2,4}(?:系统|模型|智能体)',  # 中文技术术语
        ]

        tokens = []
        for pattern in important_patterns:
            matches = re.findall(pattern, text)
            tokens.extend(matches)

        return list(set(tokens))[:10]  # 最多保留10个

    def _fallback_compress(self, text: str, target_ratio: float, start_time: float) -> CompressionResult:
        """回退到提取式压缩"""
        extractive = ExtractiveCompressor()
        result = extractive.compress(text, target_ratio)
        result.metadata["llmlingua_available"] = False
        result.metadata["fallback_reason"] = self._init_error
        result.processing_time = time.time() - start_time
        return result


# ============================================================================
# 自适应压缩器
# ============================================================================

class AdaptiveContextCompressor(BaseCompressor):
    """自适应上下文压缩器

    根据内容类型自动选择最佳压缩策略：
    - 代码/技术文档：提取式压缩（保持准确性）
    - 对话历史：抽象式压缩（提炼要点）
    - 长提示词/RAG上下文：LLMLingua压缩（高压缩率）

    选择依据：
    1. 内容类型检测
    2. 文本长度
    3. 压缩目标
    """

    def __init__(self):
        self.extractive = ExtractiveCompressor()
        self.abstractive = AbstractiveCompressor()
        self.llmlingua = LLMLinguaCompressor()

    def compress(self, text: str, target_ratio: float = 0.5,
                 content_type: Optional[str] = None) -> CompressionResult:
        """自适应压缩

        参数:
            text: 原始文本
            target_ratio: 目标压缩比
            content_type: 内容类型提示（可选）

        返回:
            压缩结果
        """
        start_time = time.time()

        # 检测内容类型
        detected_type = content_type or self._detect_content_type(text)

        # 选择压缩策略
        if detected_type == "code":
            result = self.extractive.compress(text, target_ratio)
            strategy = "extractive (代码/技术)"
        elif detected_type == "conversation":
            result = self.abstractive.compress(text, target_ratio)
            strategy = "abstractive (对话)"
        elif detected_type == "rag":
            if self.llmlingua.is_available:
                result = self.llmlingua.compress(text, target_ratio)
                strategy = "llmlingua (RAG上下文)"
            else:
                result = self.extractive.compress(text, target_ratio)
                strategy = "extractive (RAG回退)"
        elif detected_type == "document" and len(text) > 2000:
            if self.llmlingua.is_available:
                result = self.llmlingua.compress(text, target_ratio)
                strategy = "llmlingua (长文档)"
            else:
                result = self.extractive.compress(text, target_ratio)
                strategy = "extractive (长文档回退)"
        else:
            result = self.abstractive.compress(text, target_ratio)
            strategy = "abstractive (通用)"

        # 更新元数据
        result.metadata["adaptive_strategy"] = strategy
        result.metadata["detected_type"] = detected_type
        result.compression_type = CompressionType.ADAPTIVE

        return result

    def _detect_content_type(self, text: str) -> str:
        """检测内容类型"""
        # 代码检测
        code_patterns = [
            r'def \w+\(', r'class \w+:', r'import \w+',
            r'function \w+', r'const \w+ =', r'let \w+ =',
            r'```\w*\n', r'#!/'
        ]
        code_score = sum(1 for p in code_patterns if re.search(p, text))
        if code_score >= 2:
            return "code"

        # 对话检测（阈值1：出现一个对话标记就足以判断）
        conversation_patterns = [
            r'user:', r'assistant:', r'human:', r'ai:',
            r'用户:', r'助手:', r'问:', r'答:',
            r'\[user\]', r'\[assistant\]'
        ]
        conv_score = sum(1 for p in conversation_patterns
                        if re.search(p, text, re.IGNORECASE))
        if conv_score >= 1:
            return "conversation"

        # RAG 检索文档检测
        rag_patterns = [
            r'\[检索文档', r'\[来源:', r'来源:',
            r'Retrieved', r'retrieval result'
        ]
        rag_score = sum(1 for p in rag_patterns if re.search(p, text, re.IGNORECASE))
        if rag_score >= 1:
            return "rag"

        return "document"


# ============================================================================
# 渐进式压缩器
# ============================================================================

class ProgressiveCompressor:
    """
    渐进式压缩器 - 对话历史的时间维度压缩

    解决"何时压缩"的问题，按时间距离分层处理：
    - 近期对话：保留完整内容
    - 中期对话：生成摘要
    - 远期对话：完全压缩或归档

    这与上面的内容压缩器互补：渐进式压缩决定哪些内容需要压缩，
    具体的压缩执行则由提取式、抽象式等专业压缩器完成。
    """

    def __init__(self, config: Dict[str, Any]):
        """
        初始化压缩器

        参数:
            config: 压缩配置
                - recent_turns_full: 最近N轮保留完整
                - summary_batch_size: 每N轮生成一个摘要
        """
        self.config = config

    def compress_history(self, conversation_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        对对话历史应用渐进式压缩

        参数:
            conversation_history: 完整的对话历史

        返回:
            压缩后的对话历史
        """
        total_turns = len(conversation_history)
        compressed_history = []

        # 配置参数
        full_retention_turns = self.config.get("recent_turns_full", 3)
        summary_batch_size = self.config.get("summary_batch_size", 5)

        # 阶段1：远期历史 -> 生成批次摘要
        distant_history = conversation_history[:-full_retention_turns] if total_turns > full_retention_turns else []

        if distant_history:
            summaries = []
            for i in range(0, len(distant_history), summary_batch_size):
                batch = distant_history[i:i + summary_batch_size]
                summary = self._generate_conversation_summary(batch)
                batch_summary = {
                    "role": "system",
                    "content": f"[对话摘要 - 第{i//summary_batch_size + 1}批] {summary}",
                    "metadata": {"type": "compressed_history", "original_turns": len(batch)}
                }
                summaries.append(batch_summary)
            compressed_history.extend(summaries)

        # 阶段2：近期历史 -> 保留完整内容
        recent_history = conversation_history[-full_retention_turns:] if total_turns > full_retention_turns else conversation_history
        compressed_history.extend(recent_history)

        return compressed_history

    def _generate_conversation_summary(self, conversation_batch: List[Dict[str, Any]]) -> str:
        """为一批对话生成摘要"""
        conversation_text = ""
        for msg in conversation_batch:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            conversation_text += f"{role}: {content}\n"

        system_prompt = """你是一个专业的对话摘要生成助手。请为给定的对话内容生成一个简洁的摘要。

摘要要求：
1. 捕捉对话的主要话题和意图
2. 突出重要的信息和结论
3. 保持摘要简洁明了，不超过100字
4. 用客观、中性的语言描述"""

        user_prompt = f"""请为以下对话生成摘要：

对话内容：
{conversation_text.strip()}

请生成简洁的摘要："""

        try:
            summary = call_model(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=150
            )
            return summary.strip()
        except Exception as e:
            print(f"⚠️  大模型摘要生成失败: {e}")
            return self._generate_conversation_summary_fallback(conversation_batch)

    def _generate_conversation_summary_fallback(self, conversation_batch: List[Dict[str, Any]]) -> str:
        """摘要生成的回退方法"""
        user_messages = [msg for msg in conversation_batch if msg.get("role") == "user"]
        assistant_messages = [msg for msg in conversation_batch if msg.get("role") == "assistant"]

        summary_parts = []
        if user_messages:
            intents = self._extract_user_intents(user_messages)
            if intents:
                summary_parts.append(f"用户意图: {', '.join(intents)}")
        if assistant_messages:
            topics = self._extract_assistant_topics(assistant_messages)
            if topics:
                summary_parts.append(f"讨论主题: {', '.join(topics)}")

        return "；".join(summary_parts) if summary_parts else "一般对话"

    def _extract_user_intents(self, messages: List[Dict[str, Any]]) -> List[str]:
        """提取用户意图（简化实现）"""
        intents = []
        keywords = {
            "怎么": "询问方法", "如何": "询问方法",
            "什么": "询问信息", "为什么": "询问原因", "可以": "请求许可"
        }
        for msg in messages:
            content = msg.get("content", "").lower()
            for keyword, intent in keywords.items():
                if keyword in content and intent not in intents:
                    intents.append(intent)
                    break
        return intents[:2]

    def _extract_assistant_topics(self, messages: List[Dict[str, Any]]) -> List[str]:
        """提取助手讨论主题（简化实现）"""
        topics = []
        topic_keywords = {
            "python": "编程", "机器学习": "AI",
            "上下文": "智能体技术", "压缩": "数据处理"
        }
        for msg in messages:
            content = msg.get("content", "").lower()
            for keyword, topic in topic_keywords.items():
                if keyword in content and topic not in topics:
                    topics.append(topic)
                    break
        return topics[:2]


# ============================================================================
# 演示入口
# ============================================================================

def demo_context_compression():
    """演示上下文压缩技术"""
    print("=" * 60)
    print("🚀 第3章示例：上下文压缩技术演示")
    print("=" * 60)

    # 检查配置
    has_api_key = validate_config()
    if not has_api_key:
        print("⚠️  提示：未检测到API密钥，抽象式压缩将使用回退方法")
        print("   如需完整功能，请在 model_configs.json 中配置有效的 API 密钥")
    else:
        print("✅ 已检测到API密钥")
        config = env_manager.get_model_config()
        print(f"   模型：{config['model']}")
    print()

    # 准备测试文本
    test_texts = {
        "技术文档": """
上下文工程是构建现代AI智能体系统的核心技术。它涉及信息的收集、组织、压缩和检索等多个关键环节。
首先，系统需要从多个来源收集信息，包括用户输入、外部知识库、工具调用结果等。
其次，这些信息需要按照重要性和相关性进行组织，形成层次清晰的上下文结构。
然后，当上下文超出窗口限制时，必须采用压缩技术来保留核心信息。
最后，系统需要能够快速检索相关上下文，以支持智能体的决策过程。
上下文工程的核心挑战在于如何在有限的窗口空间内，最大化信息的价值密度。
这需要综合运用提取式压缩、抽象式压缩和专业压缩技术等多种方法。
""",
        "对话历史": """
user: 什么是机器学习？
assistant: 机器学习是人工智能的一个子领域，它使计算机能够从数据中学习模式，而无需明确编程。
user: 它和深度学习有什么区别？
assistant: 深度学习是机器学习的一个子集，使用多层神经网络来学习数据的复杂表示。传统机器学习通常需要人工特征工程，而深度学习可以自动学习特征。
user: Python适合学习机器学习吗？
assistant: 非常适合！Python有丰富的机器学习库，如scikit-learn、TensorFlow、PyTorch等，而且语法简洁易学。
user: 推荐一些入门资源吧
assistant: 建议从实践项目开始：1) Kaggle入门竞赛 2) fast.ai课程 3) 吴恩达的机器学习课程。这些都是很好的起点。
""",
        "RAG上下文": """
[检索文档1 - 来源: 技术规范v2.3]
智能体记忆系统采用分层架构设计，包括短期记忆、长期记忆和工作记忆三个层次。短期记忆存储当前会话的上下文信息，通常保留最近5-10轮对话。长期记忆存储跨会话的重要信息，如用户偏好和历史决策。工作记忆是当前任务执行过程中的临时存储区域。

[检索文档2 - 来源: 最佳实践指南]
在实现记忆压缩时，建议采用渐进式策略：最近的对话保持完整，中等时间段的对话生成摘要，远期对话仅保留关键信息点。这种策略能够有效平衡上下文的完整性和token消耗。

[检索文档3 - 来源: 性能测试报告]
测试结果表明，采用LLMLingua压缩技术后，平均能够将提示词长度压缩至原始的30%-50%，同时保持95%以上的任务完成质量。在RAG场景中，压缩后的检索精度仅下降2-3个百分点。
"""
    }

    # 演示1: 提取式压缩
    print("\n" + "=" * 40)
    print("📋 演示1: 提取式压缩")
    print("=" * 40)

    extractive = ExtractiveCompressor()
    result = extractive.compress(test_texts["技术文档"], target_ratio=0.5)

    print(f"\n原文 ({result.original_tokens} tokens):")
    print(f"  {test_texts['技术文档'][:100]}...")
    print(f"\n压缩后 ({result.compressed_tokens} tokens, 比例: {result.compression_ratio:.1%}):")
    print(f"  {result.compressed_text[:100]}...")
    print(f"\n节省: {result.savings_percentage:.1f}% ({result.tokens_saved} tokens)")
    print(f"耗时: {result.processing_time*1000:.1f}ms")

    # 演示2: 抽象式压缩
    print("\n" + "=" * 40)
    print("📝 演示2: 抽象式压缩")
    print("=" * 40)

    abstractive = AbstractiveCompressor()
    result = abstractive.compress(test_texts["对话历史"], target_ratio=0.4)

    print(f"\n原文 ({result.original_tokens} tokens):")
    print(f"  {test_texts['对话历史'][:100]}...")
    print(f"\n压缩后 ({result.compressed_tokens} tokens, 比例: {result.compression_ratio:.1%}):")
    print(f"  {result.compressed_text[:150]}...")
    print(f"\n节省: {result.savings_percentage:.1f}% ({result.tokens_saved} tokens)")
    print(f"使用大模型: {result.metadata.get('model_used', False)}")
    print(f"耗时: {result.processing_time*1000:.1f}ms")

    # 演示3: LLMLingua压缩
    print("\n" + "=" * 40)
    print("🔬 演示3: LLMLingua专业压缩")
    print("=" * 40)

    llmlingua = LLMLinguaCompressor()
    if llmlingua.is_available:
        print("✅ LLMLingua已加载")
    else:
        print(f"⚠️  {llmlingua._init_error}")
        print("   将使用回退压缩策略演示")

    result = llmlingua.compress(test_texts["RAG上下文"], target_ratio=0.3)

    print(f"\n原文 ({result.original_tokens} tokens):")
    print(f"  {test_texts['RAG上下文'][:100]}...")
    print(f"\n压缩后 ({result.compressed_tokens} tokens, 比例: {result.compression_ratio:.1%}):")
    print(f"  {result.compressed_text[:150]}...")
    print(f"\n节省: {result.savings_percentage:.1f}% ({result.tokens_saved} tokens)")
    print(f"耗时: {result.processing_time*1000:.1f}ms")

    # 演示4: 自适应压缩
    print("\n" + "=" * 40)
    print("🎯 演示4: 自适应压缩")
    print("=" * 40)

    adaptive = AdaptiveContextCompressor()

    for name, text in test_texts.items():
        result = adaptive.compress(text, target_ratio=0.5)
        print(f"\n[{name}]")
        print(f"  检测类型: {result.metadata.get('detected_type', 'unknown')}")
        print(f"  选用策略: {result.metadata.get('adaptive_strategy', 'unknown')}")
        print(f"  压缩比例: {result.compression_ratio:.1%}")
        print(f"  节省: {result.savings_percentage:.1f}% tokens")

    # 总结
    print("\n" + "=" * 60)
    print("✅ 演示完成！")
    print("=" * 60)

    print("\n💡 压缩技术对比:")
    print("┌─────────────┬────────────────┬─────────────────┬──────────┐")
    print("│ 压缩类型    │ 适用场景       │ 压缩率          │ 精度保持 │")
    print("├─────────────┼────────────────┼─────────────────┼──────────┤")
    print("│ 提取式      │ 技术文档/代码  │ 40%-60%         │ 高       │")
    print("│ 抽象式      │ 对话历史/叙述  │ 30%-50%         │ 中       │")
    print("│ LLMLingua   │ 长提示词/RAG   │ 5%-50% (2x-20x) │ 高       │")
    print("│ 自适应      │ 混合内容       │ 自动选择        │ 自动优化 │")
    print("└─────────────┴────────────────┴─────────────────┴──────────┘")

    print("\n📚 如需使用LLMLingua专业压缩，请运行: pip install llmlingua")


if __name__ == "__main__":
    demo_context_compression()
