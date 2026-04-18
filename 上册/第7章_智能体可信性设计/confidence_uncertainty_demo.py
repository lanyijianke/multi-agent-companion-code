#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 智能体可信性设计
示例3: 前沿置信度评估与不确定性管理
"""

import sys
import os
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
from math import exp, sqrt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMPANION_CODE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
DEFAULT_MODEL_CONFIG_FILE = os.path.join(COMPANION_CODE_ROOT, "model_configs.json")

if not os.environ.get("MODEL_CONFIG_FILE"):
    os.environ["MODEL_CONFIG_FILE"] = DEFAULT_MODEL_CONFIG_FILE

sys.path.insert(0, COMPANION_CODE_ROOT)
from model_tools import validate_config, call_model, create_client


class UncertaintySource(Enum):
    """不确定性来源"""
    DATA_QUALITY = "数据质量不足"
    AMBIGUOUS_INPUT = "输入歧义"
    KNOWLEDGE_GAP = "知识缺口"
    CONFLICTING_EVIDENCE = "证据冲突"
    OUT_OF_DISTRIBUTION = "超出训练范围"


class EscalationLevel(Enum):
    """升级级别"""
    AUTO_HANDLE = "自动处理"
    HUMAN_REVIEW = "人工复核"
    HUMAN_TAKEOVER = "人工接管"


@dataclass
class ConfidenceScore:
    """前沿置信度评分 - 集成最新学术方法"""
    overall_confidence: float  # 总体置信度 0-1
    data_confidence: float  # 数据置信度
    reasoning_confidence: float  # 推理置信度
    execution_confidence: float  # 执行置信度

    uncertainty_sources: List[UncertaintySource] = None
    explanation: str = ""

    # 新增前沿特性
    consistency_score: float = 1.0  # 一致性分数（多轮采样）
    calibrated_confidence: float = None  # 校准后置信度
    uncertainty_quantile: float = 0.5  # 不确定性分位数
    critique_findings: str = ""  # 反思式批判发现 (2026前沿)

    def __post_init__(self):
        if self.uncertainty_sources is None:
            self.uncertainty_sources = []
        # 自动计算校准置信度
        if self.calibrated_confidence is None:
            self.calibrated_confidence = self._calibrate_confidence(self.overall_confidence)

    def _calibrate_confidence(self, raw_confidence: float, temperature: float = 1.5) -> float:
        """基于 Sigmoid 的概率校准"""
        # 使用sigmoid函数进行平滑校准
        calibrated = 1 / (1 + exp(-(raw_confidence - 0.5) / temperature))
        return min(max(calibrated, 0.0), 1.0)

    def get_escalation_level(self) -> EscalationLevel:
        """根据置信度确定升级处理级别"""
        # 如果有反思批判发现严重问题，直接升级
        if self.critique_findings and "严重" in self.critique_findings:
            return EscalationLevel.HUMAN_TAKEOVER
        
        # 使用校准后的置信度（如果可用）
        score = self.calibrated_confidence if self.calibrated_confidence else self.overall_confidence
        
        # 结合一致性分数调整
        adjusted_score = score * self.consistency_score
        
        if adjusted_score >= 0.8:
            return EscalationLevel.AUTO_HANDLE
        elif adjusted_score >= 0.5:
            return EscalationLevel.HUMAN_REVIEW
        else:
            return EscalationLevel.HUMAN_TAKEOVER

    def compute_uncertainty_quantile(self, historical_confidences: List[float]) -> float:
        """计算不确定性分位数 (前沿不确定性量化)"""
        if not historical_confidences:
            return 0.5

        # 计算当前置信度在历史分布中的位置
        sorted_confidences = sorted(historical_confidences)
        n = len(sorted_confidences)

        # 找到当前置信度的位置
        for i, conf in enumerate(sorted_confidences):
            if self.overall_confidence <= conf:
                self.uncertainty_quantile = i / n
                break
        else:
            self.uncertainty_quantile = 1.0

        return self.uncertainty_quantile

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_confidence": self.overall_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "consistency_score": self.consistency_score,
            "uncertainty_quantile": self.uncertainty_quantile,
            "data_confidence": self.data_confidence,
            "reasoning_confidence": self.reasoning_confidence,
            "execution_confidence": self.execution_confidence,
            "uncertainty_sources": [s.value for s in self.uncertainty_sources],
            "explanation": self.explanation,
            "escalation_level": self.get_escalation_level().value
        }


class ConfidenceAwareAgent:
    """使用真实大模型进行置信度评估的智能体"""

    def __init__(self, name: str, use_llm: bool = True):
        if not use_llm:
            raise ValueError("第7章置信度示例必须使用真实大模型，不支持本地模拟模式。")

        if not validate_config():
            raise RuntimeError("未检测到可用的大模型配置，无法运行第7章置信度示例。")

        self.name = name
        self.use_llm = True
        self.embedding_client = None

        try:
            self.embedding_client = create_client("siliconflow")
        except Exception as e:
            raise RuntimeError(f"大模型初始化失败: {e}") from e
    
    def evaluate_confidence(
        self,
        task: str,
        context: Dict[str, Any],
        enable_consistency_check: bool = True,
        enable_self_critique: bool = True,
        num_consistency_samples: int = 3
    ) -> ConfidenceScore:
        """
        增强版置信度评估 - 集成最新学术方法

        这是核心方法，展示智能体如何使用AI量化自己的不确定性。
        严格遵循四阶段流程：
        1. 初始评估：模型给出初步答案及初始信心分
        2. 强制批判：引导模型转换视角，专门寻找"为什么这个答案可能错误"
        3. 一致性验证：通过多轮采样检查不同思考路径下结果的稳定性
        4. 最终调优：结合批判结果与一致性分数，修正最终置信度
        """

        # ========== 阶段1: 初始评估 ==========
        # 使用大模型进行综合置信度评估，获得初步信心分
        base_score = self._llm_evaluate_confidence(task, context)

        # ========== 阶段2: 强制批判 ==========
        # 引导模型转换视角，专门寻找"为什么这个答案可能错误"
        critique_findings = ""
        if enable_self_critique and base_score.overall_confidence > 0.6:
            critique_findings = self._self_reflect_critique(task, context, base_score)
            base_score.critique_findings = critique_findings

        # ========== 阶段3: 一致性验证 ==========
        # 通过多轮采样检查不同思考路径下结果的稳定性
        consistency_score = 1.0
        if enable_consistency_check:
            consistency_score = self._check_consistency(task, context, num_consistency_samples)
            base_score.consistency_score = consistency_score

        return self._finalize_confidence_score(
            base_score,
            task,
            context,
            critique_findings,
            consistency_score
        )

    def _finalize_confidence_score(
        self,
        score: ConfidenceScore,
        task: str,
        context: Dict[str, Any],
        critique_findings: str,
        consistency_score: float
    ) -> ConfidenceScore:
        """统一完成调优、解释和最终策略映射。"""
        score.critique_findings = critique_findings
        score.consistency_score = consistency_score
        score.calibrated_confidence = self._final_calibration(score, critique_findings, consistency_score)
        score.explanation = self._generate_explanation(
            score.overall_confidence,
            score.data_confidence,
            score.reasoning_confidence,
            score.execution_confidence,
            score.uncertainty_sources,
            calibrated_confidence=score.calibrated_confidence,
            consistency_score=score.consistency_score,
            critique_findings=score.critique_findings,
            original_explanation=score.explanation
        )
        return score

    def _final_calibration(
        self,
        base_score: ConfidenceScore,
        critique_findings: str,
        consistency_score: float
    ) -> float:
        """
        最终调优阶段
        
        结合批判结果与一致性分数，修正最终置信度。
        这是四阶段流程的最后一步，确保输出的置信度经过多重审视。
        """
        # 基础校准：考虑一致性分数
        calibrated = base_score._calibrate_confidence(
            base_score.overall_confidence * consistency_score
        )
        
        # 批判调整：如果发现问题，进一步降低置信度
        if critique_findings and any(kw in critique_findings for kw in ["错误", "问题", "风险", "严重"]):
            # 根据问题严重程度调整降幅
            if "严重" in critique_findings:
                calibrated *= 0.7  # 严重问题降幅更大
            else:
                calibrated *= 0.85  # 一般问题适度降低
        
        return max(0.0, min(1.0, calibrated))
    
    def _llm_evaluate_confidence(self, task: str, context: Dict[str, Any]) -> ConfidenceScore:
        """使用大模型进行智能置信度评估"""
        system_prompt = """你是一个专业的置信度评估AI，专门分析智能体执行任务时的信心程度。

            请分析给定的任务和上下文，评估以下四个维度的置信度（0.0-1.0）：
            1. data_confidence: 输入数据的质量和完整性
            2. reasoning_confidence: 推理过程的可靠性和逻辑性
            3. execution_confidence: 执行能力的匹配度和熟练度
            4. overall_confidence: 总体执行信心

            同时识别不确定性来源：
            - 数据质量不足: 数据不完整、质量差
            - 输入歧义: 任务描述模糊不清
            - 知识缺口: 缺乏相关领域知识
            - 证据冲突: 存在矛盾信息
            - 超出训练范围: 任务类型不熟悉

            请返回JSON格式：
            {
                "data_confidence": 0.0-1.0,
                "reasoning_confidence": 0.0-1.0,
                "execution_confidence": 0.0-1.0,
                "overall_confidence": 0.0-1.0,
                "uncertainty_sources": ["来源1", "来源2"],
                "explanation": "详细解释置信度评估的理由"
            }

            只返回JSON，不要其他内容。"""

        user_prompt = f"""请评估以下任务的置信度：

            任务: {task}

            上下文信息:
            {json.dumps(context, ensure_ascii=False, indent=2)}

            请从数据质量、推理逻辑、执行能力三个维度进行评估。"""

        response = call_model(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.1,  # 低温度保证一致性
            max_tokens=600
        )

        # 解析大模型响应
        result = json.loads(response.strip())

        # 映射不确定性来源
        uncertainty_sources = []
        for source_name in result.get("uncertainty_sources", []):
            if "数据" in source_name or "质量" in source_name:
                uncertainty_sources.append(UncertaintySource.DATA_QUALITY)
            elif "歧义" in source_name or "模糊" in source_name:
                uncertainty_sources.append(UncertaintySource.AMBIGUOUS_INPUT)
            elif "知识" in source_name or "缺口" in source_name:
                uncertainty_sources.append(UncertaintySource.KNOWLEDGE_GAP)
            elif "冲突" in source_name or "矛盾" in source_name:
                uncertainty_sources.append(UncertaintySource.CONFLICTING_EVIDENCE)
            elif "超出" in source_name or "不熟悉" in source_name:
                uncertainty_sources.append(UncertaintySource.OUT_OF_DISTRIBUTION)

        return ConfidenceScore(
            overall_confidence=result["overall_confidence"],
            data_confidence=result["data_confidence"],
            reasoning_confidence=result["reasoning_confidence"],
            execution_confidence=result["execution_confidence"],
            uncertainty_sources=uncertainty_sources,
            explanation=result["explanation"]
        )

    def _check_consistency(
        self,
        task: str,
        context: Dict[str, Any],
        num_samples: int = 3
    ) -> float:
        """
        一致性检查（多轮采样方法）

        通过多次采样检查推理的一致性
        一致性越高，说明模型对该任务越确定
        """

        if num_samples <= 1:
            return 1.0

        confidences = []
        explanations = []

        # 多次评估获取样本
        for i in range(num_samples):

            context_copy = context.copy()
            context_copy["_sample_id"] = i  # 用于区分样本
            score = self._llm_evaluate_confidence(task, context_copy)
            confidences.append(score.overall_confidence)
            explanations.append(score.explanation)

        # 计算一致性分数
        # 方法1: 置信度方差的倒数 (越小方差=越一致=越高分)
        mean_conf = sum(confidences) / len(confidences)
        confidence_std = (sum((c - mean_conf)**2 for c in confidences) / len(confidences)) ** 0.5

        # 方法2: 解释相似性 (简单的文本相似性检查)
        explanation_similarity = self._compute_explanation_similarity(explanations)

        # 综合一致性分数: 置信度一致性 * 解释一致性
        consistency_score = (1 - min(confidence_std * 2, 1.0)) * explanation_similarity

        final_score = max(0.0, min(1.0, consistency_score))


        return final_score

    def _self_reflect_critique(
        self,
        task: str,
        context: Dict[str, Any],
        initial_score: ConfidenceScore
    ) -> str:
        """
        反思式自我批判
        
        核心思想：不是问"这个答案对吗？"，而是问"为什么可能错？"
        这种对比式反问能更有效地发现边缘情况和潜在风险。
        
        Args:
            task: 任务描述
            context: 上下文信息
            initial_score: 初始置信度评估结果
            
        Returns:
            critique_findings: 发现的潜在问题（空字符串表示没有发现问题）
        """
        system_prompt = """你是一个专业的"对抗性批判者"（Adversarial Critic）。
你的任务是挑战和质疑智能体的决策，寻找潜在的错误、风险和盲点。

请从以下角度进行批判性思考：
1. 数据层面：输入数据是否完整？是否有歧义？是否可能被误解？
2. 逻辑层面：推理过程是否有跳跃？是否有隐含假设？
3. 边界层面：这个任务是否超出了智能体的能力范围？

注意：
- 如果你找不到明显问题，返回空字符串
- 如果发现问题，用简洁的中文描述（50字以内）
- 只有真正的风险才值得报告，不要过度批判

返回格式：直接返回问题描述，或空字符串"""

        user_prompt = f"""请批判性审视以下智能体决策：

任务: {task}
上下文: {json.dumps(context, ensure_ascii=False, indent=2)}

智能体的初步评估:
- 置信度: {initial_score.overall_confidence:.2f}
- 数据置信度: {initial_score.data_confidence:.2f}
- 推理置信度: {initial_score.reasoning_confidence:.2f}
- 解释: {initial_score.explanation}

请问：这个决策可能在哪些方面出错？"""

        response = call_model(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.3,  # 稍高温度以获得多样化批判
            max_tokens=100
        )
        
        critique = response.strip()
        # 过滤掉"没有问题"类的回复
        if any(phrase in critique for phrase in ["没有", "无", "不存在", "找不到"]):
            return ""
        return critique


    def _compute_explanation_similarity(self, explanations: List[str]) -> float:
        """
        计算解释文本的相似性分数

        使用真实 embedding 语义相似度衡量解释文本的一致性。
        """
        if len(explanations) <= 1:
            return 1.0

        if self.embedding_client is None:
            raise RuntimeError("embedding 客户端不可用，无法完成一致性评估。")

        return self._embedding_similarity(explanations)

    def _embedding_similarity(self, texts: List[str]) -> float:
        """基于 embedding 的余弦相似度，计算多段文本间的平均一致性"""
        embeddings = self.embedding_client.get_embeddings(texts)
        if not embeddings or len(embeddings) != len(texts):
            raise ValueError("embedding 返回为空")

        # 计算两两余弦相似度，取平均值
        n = len(embeddings)
        total = 0.0
        count = 0

        for i in range(n):
            for j in range(i + 1, n):
                sim = self._cosine_similarity(embeddings[i], embeddings[j])
                total += sim
                count += 1

        return total / count if count > 0 else 1.0

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """计算两个向量的余弦相似度"""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sqrt(sum(x * x for x in a))
        norm_b = sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _generate_explanation(
        self,
        overall: float,
        data: float,
        reasoning: float,
        execution: float,
        sources: List[UncertaintySource],
        calibrated_confidence: Optional[float] = None,
        consistency_score: float = 1.0,
        critique_findings: str = "",
        original_explanation: str = ""
    ) -> str:
        """生成置信度的自然语言解释"""
        explanation = original_explanation.strip()
        if explanation:
            if explanation[-1] not in "。！？":
                explanation += "。"
        else:
            explanation = f"总体置信度为 {overall:.2f}。"
        
        # 找出最薄弱的环节
        weakest = min([
            ("数据", data),
            ("推理", reasoning),
            ("执行", execution)
        ], key=lambda x: x[1])
        
        if weakest[1] < 0.7:
            explanation += f" 主要瓶颈在{weakest[0]}环节({weakest[1]:.2f})。"
        
        if sources:
            source_names = "、".join(s.value for s in sources)
            if source_names not in explanation:
                explanation += f" 不确定性来源: {source_names}。"
        
        adjusted_confidence = (calibrated_confidence if calibrated_confidence is not None else overall) * consistency_score

        # 给出建议
        if critique_findings and "严重" in critique_findings:
            explanation += " 建议转人工处理。"
        elif adjusted_confidence < 0.5:
            explanation += " 建议转人工处理。"
        elif adjusted_confidence < 0.8:
            explanation += " 建议人工复核结果。"
        else:
            explanation += " 可以自动处理。"
        
        return explanation
    
    def process_with_confidence(self, task: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """带置信度评估的任务处理"""
        print(f"\n{'='*60}")
        print(f"{self.name} 正在评估任务: {task}")
        print(f"{'='*60}")
        
        # 评估置信度
        conf_score = self.evaluate_confidence(task, context)
        
        # 显示前沿置信度分析
        print(f"\n前沿置信度分析:")
        print(f"  原始置信度: {conf_score.overall_confidence:.2f}")
        print(f"  校准置信度: {conf_score.calibrated_confidence:.2f}")
        print(f"  一致性分数: {conf_score.consistency_score:.2f}")
        print(f"  ├─ 数据置信度: {conf_score.data_confidence:.2f}")
        print(f"  ├─ 推理置信度: {conf_score.reasoning_confidence:.2f}")
        print(f"  └─ 执行置信度: {conf_score.execution_confidence:.2f}")

        if conf_score.uncertainty_sources:
            print(f"\n不确定性来源:")
            for source in conf_score.uncertainty_sources:
                print(f"  • {source.value}")

        print(f"\n解释: {conf_score.explanation}")

        # 显示前沿特性说明
        if conf_score.consistency_score < 0.8:
            print(f"⚠️  一致性较低，可能存在推理不稳定")
        if abs(conf_score.overall_confidence - conf_score.calibrated_confidence) > 0.1:
            print(f"📊 校准显著调整了置信度评估")
        
        # 显示反思式批判结果 (2026前沿)
        if conf_score.critique_findings:
            print(f"\n🔍 反思式批判发现:")
            print(f"   {conf_score.critique_findings}")
        
        # 确定处理策略
        escalation = conf_score.get_escalation_level()
        print(f"\n处理策略: {escalation.value}")
        
        # 执行任务
        result = self._execute_task(task, context, escalation)
        
        return {
            "task": task,
            "confidence_score": conf_score.to_dict(),
            "escalation_level": escalation.value,
            "result": result
        }
    
    def _execute_task(self, task: str, context: Dict[str, Any], escalation: EscalationLevel) -> str:
        """执行任务（真实模型调用）"""
        if escalation == EscalationLevel.HUMAN_TAKEOVER:
            return f"🚫 [系统拒绝执行] 任务已转人工处理: {task}"

        prefix = ""
        if escalation == EscalationLevel.HUMAN_REVIEW:
            prefix = "⚠ [需人工复核] "

        # 构造执行Prompt
        system_prompt = "你是一个执行型智能体。请根据给定的任务和上下文，直接执行任务并给出结果。"
        user_prompt = f"任务: {task}\n上下文: {json.dumps(context, ensure_ascii=False)}"

        response = call_model(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7
        )
        return f"{prefix}执行结果: {response}"


def demo_confidence_scenarios():
    """演示不同置信度场景"""
    agent = ConfidenceAwareAgent("数据分析智能体", use_llm=True)

    # 场景1: 高置信度场景
    print("\n" + "="*60)
    print("场景1: 高置信度任务")
    print("="*60)


    result1 = agent.process_with_confidence(
        task="分析销售数据并生成月度报告",
        context={
            "required_fields": ["sales_data", "date_range"],
            "provided_data": {
                "sales_data": "完整数据",
                "date_range": "2024-01"
            },
            "data_quality": 0.95,
            "is_ambiguous": False
        }
    )

    
    # 场景2: 中等置信度场景
    print("\n" + "="*60)
    print("场景2: 中等置信度任务（数据不完整）")
    print("="*60)
    
    result2 = agent.process_with_confidence(
        task="分析客户行为并预测流失率",
        context={
            "required_fields": ["customer_data", "behavior_log", "demographics"],
            "provided_data": {
                "customer_data": "部分数据",
                "behavior_log": "完整"
            },
            "data_quality": 0.6,
            "is_ambiguous": False
        }
    )
    
    # 场景3: 低置信度场景
    print("\n" + "="*60)
    print("场景3: 低置信度任务（能力不匹配）")
    print("="*60)
    
    result3 = agent.process_with_confidence(
        task="处理客户语音投诉并提取关键信息",
        context={
            "required_fields": ["audio_file"],
            "provided_data": {"audio_file": "complaint.mp3"},
            "data_quality": 0.9,
            "is_ambiguous": False
        }
    )
    
    # 场景4: 歧义场景
    print("\n" + "="*60)
    print("场景4: 输入歧义场景")
    print("="*60)
    
    result4 = agent.process_with_confidence(
        task="分析那个数据",  # 不明确的指代
        context={
            "required_fields": ["data"],
            "provided_data": {"data": "某些数据"},
            "data_quality": 0.8,
            "is_ambiguous": True
        }
    )
    
    return [result1, result2, result3, result4]


def main():
    """主函数"""

    print("第7章 智能体可信性设计")
    print("示例3: 前沿大模型置信度评估与不确定性管理")
    print("=" * 60)
    print("运行前请确保已配置可用的大模型与 embedding 服务。")


    results = demo_confidence_scenarios()

    
    # 总结
    print("\n" + "="*60)
    print("场景总结")
    print("="*60)
    
    for i, result in enumerate(results, 1):
        conf = result["confidence_score"]["overall_confidence"]
        escalation = result["escalation_level"]
        print(f"\n场景{i}: 置信度{conf:.2f} -> {escalation}")
    
    print("\n前沿核心要点:")
    print("1. 多维度量化智能体对自己决策的信心程度")
    print("2. 深度分析不确定性的具体来源")
    print("3. 一致性检查确保推理稳定性")
    print("4. Sigmoid 概率校准提升置信度准确性")
    print("5. 智能触发人工介入决策")
    print("6. 生成可理解的置信度解释")


if __name__ == "__main__":
    main()
