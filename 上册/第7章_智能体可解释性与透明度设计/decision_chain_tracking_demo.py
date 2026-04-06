#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第7章 智能体可解释性与透明度设计
示例1: 决策链追踪系统

演示多智能体系统中的决策过程追踪：
- 记录每个智能体的决策步骤
- 可视化决策链
- 提供决策理由解释
- 支持决策审计
"""

import sys
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import json

# 添加上级目录到路径以导入model_tools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from model_tools import VolcEngineClient as ModelClient, EnvironmentManager as EnvManager, validate_config, call_model


class DecisionType(Enum):
    """决策类型"""
    TASK_DECOMPOSITION = "任务分解"
    AGENT_ASSIGNMENT = "智能体分配"
    RESULT_SYNTHESIS = "结果综合"
    CONFLICT_RESOLUTION = "冲突解决"


class ConfidenceLevel(Enum):
    """置信度等级"""
    HIGH = "高"
    MEDIUM = "中"
    LOW = "低"


@dataclass
class DecisionStep:
    """决策步骤记录"""
    step_id: str
    agent_name: str
    decision_type: DecisionType
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    reasoning: str
    confidence: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    dependencies: List[str] = field(default_factory=list)  # 依赖的前置步骤ID
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "step_id": self.step_id,
            "agent_name": self.agent_name,
            "decision_type": self.decision_type.value,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "confidence_level": self._get_confidence_level(),
            "timestamp": self.timestamp,
            "dependencies": self.dependencies
        }
    
    def _get_confidence_level(self) -> str:
        """获取置信度等级"""
        if self.confidence >= 0.8:
            return ConfidenceLevel.HIGH.value
        elif self.confidence >= 0.5:
            return ConfidenceLevel.MEDIUM.value
        else:
            return ConfidenceLevel.LOW.value


class DecisionTracker:
    """决策追踪器"""
    
    def __init__(self):
        self.decision_chain: List[DecisionStep] = []
        self.step_counter = 0
    
    def record_decision(
        self,
        agent_name: str,
        decision_type: DecisionType,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        reasoning: str,
        confidence: float,
        dependencies: List[str] = None
    ) -> str:
        """
        记录一个决策步骤
        
        返回:
            str: 步骤ID
        """
        self.step_counter += 1
        step_id = f"step_{self.step_counter:03d}"
        
        step = DecisionStep(
            step_id=step_id,
            agent_name=agent_name,
            decision_type=decision_type,
            input_data=input_data,
            output_data=output_data,
            reasoning=reasoning,
            confidence=confidence,
            dependencies=dependencies or []
        )
        
        self.decision_chain.append(step)
        return step_id
    
    def get_chain_summary(self) -> str:
        """获取决策链摘要"""
        if not self.decision_chain:
            return "决策链为空"
        
        summary = f"\n{'='*60}\n决策链摘要 (共{len(self.decision_chain)}步)\n{'='*60}\n"
        
        for step in self.decision_chain:
            summary += f"\n[{step.step_id}] {step.agent_name} - {step.decision_type.value}\n"
            summary += f"  置信度: {step.confidence:.2f} ({step._get_confidence_level()})\n"
            summary += f"  决策理由: {step.reasoning}\n"
            
            if step.dependencies:
                summary += f"  依赖步骤: {', '.join(step.dependencies)}\n"
        
        return summary
    
    def visualize_chain(self) -> str:
        """可视化决策链（文本版）"""
        if not self.decision_chain:
            return "决策链为空"
        
        viz = f"\n{'='*60}\n决策链可视化\n{'='*60}\n\n"
        
        for i, step in enumerate(self.decision_chain):
            # 绘制步骤框
            viz += f"┌─ 步骤 {i+1}: {step.step_id} ─┐\n"
            viz += f"│ 智能体: {step.agent_name}\n"
            viz += f"│ 类型: {step.decision_type.value}\n"
            viz += f"│ 置信度: {step.confidence:.2f}\n"
            viz += f"└{'─'*30}┘\n"
            
            # 绘制连接线
            if i < len(self.decision_chain) - 1:
                viz += "     ↓\n"
        
        return viz
    
    def export_to_json(self, filepath: str = "decision_chain.json"):
        """导出决策链为JSON格式"""
        data = {
            "total_steps": len(self.decision_chain),
            "created_at": datetime.now().isoformat(),
            "decision_chain": [step.to_dict() for step in self.decision_chain]
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"\n✓ 决策链已导出到: {filepath}")


class MultiAgentSystem:
    """多智能体系统示例"""
    
    def __init__(self, use_llm: bool = False):
        self.tracker = DecisionTracker()
        self.use_llm = use_llm
        self.model_client = None
        
        if use_llm:
            try:
                env_manager = EnvManager()
                config = env_manager.get_model_config()
                self.model_client = ModelClient(
                    api_key=config['api_key'],
                    base_url=config['base_url'],
                    model=config['model']
                )
                print("✓ 已启用LLM增强解释")
            except Exception as e:
                print(f"⚠ LLM初始化失败，使用本地模式: {e}")
                self.use_llm = False
    
    def distill_reasoning(self, raw_reasoning: str) -> str:
        """
        推理蒸馏：将冗长的原始思维链提炼为简洁的审计摘要
        
        这是 7.3 节"思考是为了解题，解释是为了审计"的核心实现。
        原始的推理过程（Raw Reasoning Tokens）往往包含自我纠错、
        试探性思考和冗余信息，直接展示给用户或审计员是不负责任的。
        
        参数:
            raw_reasoning: 模拟的原始推理文本（如 o1/R1 的内部思维链）
        返回:
            str: 提炼后的审计摘要
        """
        if not self.use_llm or not raw_reasoning:
            return raw_reasoning[:100] + "..." if len(raw_reasoning) > 100 else raw_reasoning
        
        distill_prompt = f"""你是一个审计摘要分析师。以下是智能体的原始推理草稿，
可能包含自我纠错、试探性思考和冗余信息。

请将其提炼为一段 80 字以内的"审计结论"，重点说明决策的核心逻辑。
要求：直接返回摘要，语气平实严谨，不需要额外格式。

原始推理:
{raw_reasoning}
"""
        try:
            return call_model(distill_prompt, temperature=0.3, max_tokens=150)
        except Exception as e:
            print(f"⚠ 推理蒸馏失败: {e}")
            return raw_reasoning[:100] + "..."
    
    def process_user_request(self, request: str):
        """
        处理用户请求的完整流程 (真实模型驱动)
        """
        print(f"\n{'='*60}")
        print(f"用户请求: {request}")
        print(f"{'='*60}\n")
        
        if not self.use_llm:
            print("⚠ 未启用LLM，无法执行真实决策链。请配置API Key以运行真实演示。")
            return

        # 步骤1: 协调者分解任务
        subtasks = self._llm_decompose_task(request)
        step1_id = self.tracker.record_decision(
            agent_name="任务协调者",
            decision_type=DecisionType.TASK_DECOMPOSITION,
            input_data={"user_request": request},
            output_data={"subtasks": subtasks},
            reasoning="基于用户请求的语义分析，将其拆解为独立的可执行步骤",
            confidence=0.92
        )
        print(f"✓ [{step1_id}] 任务协调者: 已分解为 {len(subtasks)} 个子任务")

        # 步骤2: 分配智能体 (简单逻辑：根据任务关键词分配)
        assignments = {}
        for task in subtasks:
            if "收集" in task or "获取" in task:
                assignments[task] = "数据采集智能体"
            elif "分析" in task:
                assignments[task] = "分析智能体"
            elif "报告" in task or "生成" in task:
                assignments[task] = "文档智能体"
            else:
                assignments[task] = "通用智能体"
        
        step2_id = self.tracker.record_decision(
            agent_name="任务协调者",
            decision_type=DecisionType.AGENT_ASSIGNMENT,
            input_data={"subtasks": subtasks},
            output_data={"assignments": assignments},
            reasoning="根据子任务的关键词特征匹配最合适的专业智能体",
            confidence=0.88,
            dependencies=[step1_id]
        )
        print(f"✓ [{step2_id}] 任务协调者: 已完成智能体分配")

        # 步骤3-N: 执行子任务
        execution_results = {}
        last_step_ids = [step2_id]
        
        for task, agent_name in assignments.items():
            print(f"  → {agent_name} 正在执行: {task}...")
            result, task_reasoning = self._llm_execute_task(agent_name, task, request)

            step_id = self.tracker.record_decision(
                agent_name=agent_name,
                decision_type=DecisionType.TASK_DECOMPOSITION, # 这里的类型稍微有点复用，实际是执行
                input_data={"task": task},
                output_data={"result": result[:100] + "..."}, # 截断显示
                reasoning=task_reasoning,
                confidence=0.85, # 简化处理，实际可由模型评估
                dependencies=[step2_id]
            )
            execution_results[task] = result
            last_step_ids.append(step_id)
            print(f"✓ [{step_id}] {agent_name}: 子任务完成")

        # 步骤N+1: 结果综合
        final_report = self._llm_synthesize_results(request, execution_results)
        step_final_id = self.tracker.record_decision(
            agent_name="任务协调者",
            decision_type=DecisionType.RESULT_SYNTHESIS,
            input_data={"subtask_results": list(execution_results.keys())},
            output_data={"final_summary": final_report[:100] + "..."},
            reasoning="汇总所有子任务的执行结果，生成最终回复",
            confidence=0.9,
            dependencies=last_step_ids
        )
        print(f"✓ [{step_final_id}] 任务协调者: 结果综合完成")

        # 生成自然语言解释（含推理蒸馏演示）
        if self.model_client:
            self._generate_llm_explanation(request)
            self._demo_reasoning_distillation()

    def _llm_decompose_task(self, request: str) -> List[str]:
        """使用大模型分解任务"""
        prompt = f"请将该任务分解为3-5个简短的子任务步骤。只返回JSON字符串列表，如['步骤1', '步骤2']。\n任务：{request}"
        try:
            resp = call_model(prompt, temperature=0.1)
            # 简单的清理和解析
            json_str = resp.strip()
            if "```json" in json_str:
                json_str = json_str.split("```json")[1].split("```")[0]
            elif "```" in json_str:
                json_str = json_str.split("```")[1].split("```")[0]
            return json.loads(json_str)
        except:
            return ["分析需求", "执行核心逻辑", "整理结果"] # 降级

    def _llm_execute_task(self, agent_name: str, task: str, original_request: str) -> Tuple[str, str]:
        """使用大模型执行子任务，同时生成决策理由"""
        prompt = f"""你是{agent_name}。用户原始请求是：{original_request}。
请执行子任务：{task}。

请按以下格式返回：
结果：<执行结果>
理由：<一句话说明为什么由你来执行这个子任务>"""
        response = call_model(prompt, temperature=0.7)

        # 解析结果和理由
        result = response
        reasoning = f"{agent_name}执行子任务：{task}"
        if "理由：" in response:
            parts = response.split("理由：", 1)
            result = parts[0].strip()
            if result.startswith("结果："):
                result = result[3:].strip()
            reasoning = parts[1].strip().rstrip("。")
        return result, reasoning

    def _llm_synthesize_results(self, request: str, results: Dict[str, str]) -> str:
        """使用大模型综合结果"""
        context = "\n".join([f"任务【{k}】结果：{v}" for k, v in results.items()])
        prompt = f"请根据以下子任务执行结果，回答用户的原始请求。\n原始请求：{request}\n\n执行结果：\n{context}"
        return call_model(prompt, temperature=0.7)
    
    def _generate_llm_explanation(self, request: str):
        """使用大模型生成自然语言的决策解释"""
        chain_data = [step.to_dict() for step in self.tracker.decision_chain]
        
        prompt = f"""请基于以下多智能体系统的决策链，生成一段简洁的自然语言解释，说明系统是如何处理用户请求的。

用户请求: {request}

决策链: {json.dumps(chain_data, ensure_ascii=False, indent=2)}

请用3-5句话总结整个决策过程，重点说明：
1. 任务如何被分解
2. 哪些智能体参与了处理
3. 是否有需要注意的地方（如低置信度）
"""
        
        try:
            response = call_model(
                prompt=prompt,
                temperature=0.7,
                max_tokens=500
            )
            
            print(f"\n{'='*60}")
            print("AI生成的决策解释:")
            print(f"{'='*60}")                             
            print(response)
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"⚠ LLM解释生成失败: {e}")
    
    def _demo_reasoning_distillation(self):
        """演示推理蒸馏的效果"""
        # 模拟一段冗长的原始推理（类似 o1/R1 的内部思考）
        raw_reasoning = """嗯，用户要销售数据分析报告...先看看有哪些数据...
等等，销售数据可能在不同系统里？应该先问清楚是哪个月份的...
算了，题目说了"过去一个月"，那就假设是上个月吧。
需要什么指标呢？销售额、订单量、客单价...对了还有同比环比。
如果数据不全怎么办？先假设数据完整，不行再说。
我决定：先获取数据 -> 清洗 -> 分析 -> 生成报告。
这个分解应该是对的...但如果用户只要一个简单汇总呢？
管他的，先按完整流程来，毕竟"分析"嘛肯定要详细点。"""
        
        print(f"\n{'='*60}")
        print("推理蒸馏演示")
        print(f"{'='*60}")
        print("\n【原始推理草稿】(模拟 Raw Reasoning Tokens):")
        print(raw_reasoning)
        
        distilled = self.distill_reasoning(raw_reasoning)
        
        print(f"\n【蒸馏后审计摘要】:")
        print(distilled)
        print(f"\n{'='*60}\n")


def demo_basic_tracking():
    """演示基础的决策追踪"""
    print("\n" + "="*60)
    print("演示1: 基础决策追踪（本地模式）")
    print("="*60)
    
    system = MultiAgentSystem(use_llm=False)
    system.process_user_request("分析过去一个月的销售数据并生成报告")
    
    # 显示决策链摘要
    print(system.tracker.get_chain_summary())
    
    # 可视化决策链
    print(system.tracker.visualize_chain())
    
    # 导出JSON
    system.tracker.export_to_json("decision_chain_demo.json")


def demo_llm_enhanced_tracking():
    """演示大模型增强的决策追踪"""
    print("\n" + "="*60)
    print("演示2: LLM增强决策追踪")
    print("="*60)
    
    try:
        system = MultiAgentSystem(use_llm=True)
        system.process_user_request("分析过去一个月的销售数据并生成报告")
        
        # 显示决策链摘要
        print(system.tracker.get_chain_summary())
        
    except Exception as e:
        print(f"⚠ LLM模式运行失败: {e}")
        print("提示: 请确保已配置环境变量 OPENAI_API_KEY 和 OPENAI_BASE_URL")


def main():
    """主函数"""
    print("第7章 智能体可解释性与透明度设计")
    print("=" * 60)
    
    # 演示1: 基础追踪
    demo_basic_tracking()
    
    # 演示2: 大模型增强（可选）
    print("\n\n是否尝试LLM增强模式? (需要配置API密钥)")
    print("如果已配置，将自动运行...")
    
    try:
        env_manager = EnvManager()
        config = env_manager.get_model_config()
        if config['api_key']:
            demo_llm_enhanced_tracking()
        else:
            print("⚠ 未检测到API密钥，跳过LLM增强演示")
    except:
        print("⚠ 跳过LLM增强演示")
    
    print("\n" + "="*60)
    print("演示完成！")
    print("="*60)


if __name__ == "__main__":
    main()
