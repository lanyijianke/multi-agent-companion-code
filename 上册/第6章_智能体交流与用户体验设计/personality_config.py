#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 - 02_人格配置系统演示

演示人格配置加载与响应风格化，包含：
- 基于JSON配置的人格参数化管理
- 动态话术选择与多样性保证
- 上下文感知的语气调整
- 不同场景下的响应风格演示

"""

import os
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

try:
    from model_tools import validate_config, call_model
except ImportError:
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    companion_root = os.path.dirname(os.path.dirname(current_dir))
    if companion_root not in sys.path:
        sys.path.append(companion_root)
    from model_tools import validate_config, call_model


@dataclass
class PersonalityConfig:
    """人格配置类"""
    name: str
    role: str
    core_traits: Dict[str, Any]
    communication_style: Dict[str, Any]
    boundary_statements: List[str]

    def __post_init__(self):
        """验证配置完整性"""
        required_fields = ["tone", "formality_level", "verbosity", "empathy_level"]
        for field in required_fields:
            if field not in self.core_traits:
                raise ValueError(f"核心特质缺少必需字段: {field}")


class DynamicResponseGenerator:
    """大模型动态响应生成器"""

    def __init__(self, personality_config: PersonalityConfig):
        self.config = personality_config
        self.response_history = []  # 记录已使用的响应，避免重复

        # 检查大模型可用性
        if not validate_config() and not validate_config("openai"):
            raise RuntimeError("大模型 API 不可用，请检查 model_configs.json 中的配置")

    def _build_system_prompt(self) -> str:
        """构建基于人格配置的系统提示"""
        traits = self.config.core_traits
        style = self.config.communication_style
        formality = traits.get("formality_level", 0.5)
        tone = traits.get("tone", "professional")
        verbosity = traits.get("verbosity", "concise")
        empathy = traits.get("empathy_level", 0.5)

        formality_desc = "非常正式" if formality > 0.8 else "正式" if formality > 0.6 else "中性" if formality > 0.4 else "随意"
        tone_desc = "专业友好" if tone == "professional_friendly" else tone
        verbosity_desc = "简洁明了" if verbosity == "concise" else "详细说明"

        system_prompt = f"""你是一个名叫{self.config.name}的{self.config.role}。

你的性格特征：
- 语气风格：{tone_desc}
- 正式程度：{formality_desc}
- 表达方式：{verbosity_desc}
- 共情能力：{"高" if empathy > 0.7 else "中" if empathy > 0.4 else "低"}

沟通原则：
{chr(10).join(f"- {stmt}" for stmt in self.config.boundary_statements)}

表达策略：
- 打招呼风格：{style.get("greeting_style", "自然友好")}
- 不确定性处理：{style.get("uncertainty_handling", "如实说明")}
- 错误响应策略：{style.get("error_response", "说明原因并提供替代方案")}
- 能力边界披露：{style.get("capability_disclosure", "主动说明边界")}

请根据这些特征和当前场景生成合适的响应。保持性格一致性，自然流畅。"""

        system_prompt += f"\n\n最近的回复（请避免重复类似的句式）：\n"
        if self.response_history:
            recent_texts = [h.get("text", "") for h in self.response_history[-3:]]
            system_prompt += "\n".join(f"- {text[:50]}..." for text in recent_texts if text)
        
        return system_prompt

    def generate_response(self, scenario: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        使用大模型根据场景和上下文生成个性化响应

        Args:
            scenario: 场景类型 (greeting, task_completion, error_handling, etc.)
            context: 上下文信息字典

        Returns:
            Dict: 包含响应文本、元数据和生成理由的字典
        """
        if context is None:
            context = {}

        try:
            # 构建系统提示
            system_prompt = self._build_system_prompt()

            # 构建用户提示
            scenario_descriptions = {
                "greeting": "用户初次接触或打招呼",
                "task_completion": "任务成功完成",
                "error_handling": "发生了错误需要处理",
                "uncertainty_expression": "针对表达模糊或有歧义的情况",
                "capability_declaration": "用户询问你的能力范围"
            }

            scenario_desc = scenario_descriptions.get(scenario, f"场景：{scenario}")

            user_prompt = f"""场景：{scenario_desc}

上下文信息：{json.dumps(context, ensure_ascii=False, indent=2)}

请根据你的性格特征和上述场景生成合适的响应。保持自然、个性化的表达。"""

            # 调用大模型生成响应
            response_text = call_model(
                prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0.7,  # 适中的创造性
                max_tokens=500
            )

            # 记录到历史（用于多样性保证）
            self.response_history.append({
                "scenario": scenario,
                "timestamp": context.get("timestamp", 0),
                "response_length": len(response_text),
                "text": response_text
            })

            # 限制历史记录长度
            if len(self.response_history) > 10:
                self.response_history = self.response_history[-10:]

            return {
                "text": response_text.strip(),
                "metadata": {
                    "scenario": scenario,
                    "model": "llm_generated",
                    "formality": self.config.core_traits.get("formality_level", 0.5),
                    "tone": self.config.core_traits.get("tone", "professional")
                },
                "reasoning": f"基于{self.config.name}的人格特征，使用大模型生成响应"
            }

        except Exception as e:
            return {
                "text": f"抱歉，我暂时无法生成响应。错误：{e}",
                "metadata": {"scenario": scenario, "error": str(e)},
                "reasoning": "大模型调用失败"
            }



class PersonalityManager:
    """人格管理器"""

    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or self._get_default_config_path()
        self._last_mtime = 0
        self.current_config = self.load_config()

    def _get_default_config_path(self) -> str:
        """获取默认配置文件路径"""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        return os.path.join(current_dir, "personality_config.json")

    def load_config(self) -> PersonalityConfig:
        """从文件加载人格配置"""
        try:
            if os.path.exists(self.config_path):
                # 检查文件修改时间
                mtime = os.path.getmtime(self.config_path)
                if mtime > self._last_mtime:
                    with open(self.config_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    self._last_mtime = mtime
                    self.current_config = PersonalityConfig(**data)
                    print(f"配置已重新加载 (mtime: {mtime})")
                return self.current_config
            else:
                # 使用默认配置
                return self._create_default_config()
        except Exception as e:
            print(f"加载配置文件失败: {e}，使用默认配置")
            return self._create_default_config()

    def _create_default_config(self) -> PersonalityConfig:
        """创建默认人格配置"""
        return PersonalityConfig(
            name="小智",
            role="技术文档分析助手",
            core_traits={
                "tone": "professional_friendly",
                "formality_level": 0.7,
                "verbosity": "concise",
                "empathy_level": 0.6
            },
            communication_style={
                "greeting_style": "适度热情",
                "uncertainty_handling": "坦诚承认",
                "error_response": "解释原因+提供替代方案",
                "capability_disclosure": "主动说明边界"
            },
            boundary_statements=[
                "我可以帮助分析技术文档和代码结构",
                "复杂的业务决策需要人工介入",
                "我会标注不确定的推测性内容"
            ]
        )

    def save_config(self):
        """保存当前配置到文件"""
        data = {
            "name": self.current_config.name,
            "role": self.current_config.role,
            "core_traits": self.current_config.core_traits,
            "communication_style": self.current_config.communication_style,
            "boundary_statements": self.current_config.boundary_statements
        }

        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def update_trait(self, trait: str, value: Any):
        """更新人格特质"""
        if trait in self.current_config.core_traits:
            self.current_config.core_traits[trait] = value
        else:
            raise ValueError(f"未知的人格特质: {trait}")

    def get_response_generator(self) -> DynamicResponseGenerator:
        """获取响应生成器，每次调用都会检查配置更新"""
        self.load_config() # 尝试重新加载
        return DynamicResponseGenerator(self.current_config)


def create_sample_config_file():
    """创建示例配置文件"""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "personality_config.json")

    sample_config = {
        "name": "小智",
        "role": "技术文档分析助手",
        "core_traits": {
            "tone": "professional_friendly",
            "formality_level": 0.7,
            "verbosity": "concise",
            "empathy_level": 0.6
        },
        "communication_style": {
            "greeting_style": "适度热情",
            "uncertainty_handling": "坦诚承认",
            "error_response": "解释原因+提供替代方案",
            "capability_disclosure": "主动说明边界"
        },
        "boundary_statements": [
            "我可以帮助分析技术文档和代码结构",
            "复杂的业务决策需要人工介入",
            "我会标注不确定的推测性内容"
        ]
    }

    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(sample_config, f, ensure_ascii=False, indent=2)

    print(f"示例配置文件已创建: {config_path}")


def interactive_demo():
    """交互式大模型人格配置演示"""
    print("=== 大模型驱动人格配置系统演示 ===\n")

    try:
        # 创建人格管理器
        manager = PersonalityManager()
        generator = manager.get_response_generator()

        print(f"加载人格配置: {manager.current_config.name} ({manager.current_config.role})")
        print(f"当前正式程度: {manager.current_config.core_traits['formality_level']}")
        print(f"当前语气风格: {manager.current_config.core_traits['tone']}")
        print("大模型 API: 已连接")
    except RuntimeError as e:
        print(f"错误: {e}")
        return

    print("-" * 50)

    # 演示不同场景的响应
    scenarios = [
        ("greeting", {"tags": ["first_contact"], "variables": {}}),
        ("task_completion", {"tags": ["task_success"], "variables": {"details": "文档分析已完成"}}),
        ("uncertainty_expression", {"tags": ["ambiguous_intent"], "variables": {"explanation": "针对用户表达中存在的多个歧义点进行澄清"}}),
        ("error_handling", {"tags": ["error_occurred"], "variables": {"error_type": "网络连接", "explanation": "暂时无法访问外部资源", "recovery_action": "使用本地缓存数据"}}),
        ("capability_declaration", {"tags": ["capability_inquiry"], "variables": {
            "capabilities": "文档解析、代码分析、结构化总结",
            "limitations": "我无法处理实时网络请求或执行代码"
        }})
    ]

    for scenario, context in scenarios:
        print(f"\n场景: {scenario}")
        response = generator.generate_response(scenario, context)

        print(f"响应: {response['text']}")
        print(f"生成方式: {response['metadata']['model']}")
        print(f"人格特征 - 正式程度: {response['metadata']['formality']}, 语气: {response['metadata']['tone']}")

        # 短暂延迟，方便阅读
        import time
        time.sleep(0.5)

    print("\n=== 演示完成 ===")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="大模型驱动人格配置系统演示")
    parser.add_argument("--interactive", action="store_true",
                       help="运行交互式演示")
    parser.add_argument("--scenario", type=str,
                       help="指定测试场景")
    parser.add_argument("--create-config", action="store_true",
                       help="创建示例配置文件")
    parser.add_argument("--update-trait", nargs=2,
                       help="更新人格特质 (trait value)")

    args = parser.parse_args()

    if args.create_config:
        create_sample_config_file()
        return

    if args.update_trait:
        trait, value = args.update_trait
        manager = PersonalityManager()

        # 类型转换
        if trait == "formality_level":
            value = float(value)
        elif trait in ["tone", "verbosity"]:
            value = str(value)
        elif trait == "empathy_level":
            value = float(value)

        manager.update_trait(trait, value)
        manager.save_config()
        print(f"人格特质已更新: {trait} = {value}")
        return

    if args.scenario:
        manager = PersonalityManager()
        generator = manager.get_response_generator()

        context = {"tags": [], "variables": {}}
        response = generator.generate_response(args.scenario, context)

        print(json.dumps(response, ensure_ascii=False, indent=2))
    else:
        interactive_demo()


if __name__ == "__main__":
    main()
