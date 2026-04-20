#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第1章 - 01_动态角色生成器演示

本Demo展示如何利用大模型强大的推理能力，根据一个模糊的任务描述，
"凭空"设计出一整个专家团队，并让它们立即投入协作。

- 核心概念1: RoleGenerator - 角色生成器，根据任务自动设计专家团队
- 核心概念2: Role - 角色容器类，注入system_prompt作为"灵魂"
- 核心概念3: CollaborationSession - 协作会话，编排多角色协作流程
- 工程亮点: Pydantic 数据契约，实现结构化输出的类型安全校验
"""

import json
import sys
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class RoleGenerationError(Exception):
    """角色生成过程中的错误，包含原始响应以便排查"""
    def __init__(self, message: str, raw_response: str = ""):
        super().__init__(message)
        self.raw_response = raw_response


# 确保可以导入 model_tools
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from companion_code.model_tools.model_client import create_client


# ---- 数据契约：用 Pydantic 定义结构化输出的「模具」 ----
# 相比原生字典，Pydantic 提供类型校验、缺失字段默认值填充和序列化保障，
# 当大模型返回的 JSON 结构不完整时，系统在解析阶段就能给出明确的错误信息。

class TaskAnalysis(BaseModel):
    """任务特征分析结果"""
    task_type: str = Field(description="任务类型：创作/分析/决策/问题解决")
    complexity: str = Field(default="medium", description="复杂度等级")
    required_skills: List[str] = Field(default_factory=list)
    key_challenges: List[str] = Field(default_factory=list)


class RoleConfig(BaseModel):
    """单个角色的结构化配置"""
    name: str = Field(description="角色名称")
    description: str = Field(default="", description="角色核心价值")
    expertise: List[str] = Field(default_factory=list)
    system_prompt: str = Field(default="", description="系统提示词")


class TeamConfig(BaseModel):
    """团队整体配置"""
    team_name: str = Field(default="默认团队")
    collaboration_mode: str = Field(default="sequential")
    roles: List[RoleConfig] = Field(default_factory=list)


class RoleGenerator:
    """动态角色生成器：根据任务自动设计专家团队"""

    def __init__(self, client):
        self.client = client
        self.meta_system_prompt = """
你是一个资深的组织架构专家。你的任务是根据用户需求，设计一个由2-4个智能体组成的专家团队。

对于每个角色，你需要定义：
1. name: 角色名称（如"严谨的审计师"、"创意总监"）
2. description: 一句话描述该角色的核心价值
3. expertise: 该角色的专业领域列表
4. system_prompt: 完整的系统提示词，必须包含：
   - 角色背景和性格特点
   - 具体职责和工作方式
   - 输出格式要求
   - 必要的约束条件

设计原则：
- 角色之间职责互补，避免重叠
- 每个角色专注于任务的一个关键方面
- 考虑协作顺序和依赖关系

请返回标准的 JSON 格式，结构如下：
{
    "team_name": "团队名称",
    "collaboration_mode": "sequential",
    "roles": [
        {
            "name": "角色名",
            "description": "描述",
            "expertise": ["专长1", "专长2"],
            "system_prompt": "系统提示词"
        }
    ]
}

请仅返回 JSON，不要包含任何 Markdown 格式或额外说明。
"""

    def _parse_json(self, text: str) -> dict:
        """防御式 JSON 解析：清洗大模型输出中常见的格式污染

        工程提示：即使是用正则提取代码块，当 JSON 内容本身包含反引号时
        仍可能误伤。生产环境应优先使用模型的 JSON Mode 或 Structured Output
        能力（如 OpenAI 的 response_format、Anthropic 的 tool_use），
        从协议层面保证输出格式的可靠性。
        """
        import re
        # 用正则精确提取 Markdown 代码块内的内容，避免暴力替换误伤 JSON 内部结构
        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
        clean = match.group(1).strip() if match else text.strip()
        return json.loads(clean)

    def _parse_json_with_retry(self, text: str, max_retries: int = 1) -> dict:
        """带重试的 JSON 解析：解析失败时让模型修正格式

        大模型输出 JSON 不稳定是常见问题。与其直接丢弃失败结果，
        不如把原始响应和错误信息一起喂回模型，让它自己修正——
        成功率比从零重新生成高得多，因为模型能看到自己之前的输出。
        """
        try:
            return self._parse_json(text)
        except (json.JSONDecodeError, AttributeError) as e:
            if max_retries <= 0:
                raise RoleGenerationError(
                    f"JSON 解析失败（已重试），原始错误：{e}",
                    raw_response=text
                )
            print(f"  ⚠️ JSON 解析失败，正在请求模型修正格式...")
            fix_prompt = f"""
以下 JSON 文本解析失败，错误信息：{e}
请修正后返回合法的 JSON，不要添加任何额外说明。

原始文本：
{text}
"""
            fixed = self.client.call_model(prompt=fix_prompt)
            return self._parse_json_with_retry(fixed, max_retries=max_retries - 1)

    def analyze_task(self, user_task: str) -> TaskAnalysis:
        """分析任务特征，返回经 Pydantic 验证的结构化结果"""
        print("🔍 正在分析任务特征...")
        analysis_prompt = f"""
分析以下任务的特征：
任务：{user_task}

请仅返回 JSON 格式，不要包含任何 Markdown 格式：
{{
    "task_type": "创作/分析/决策/问题解决",
    "complexity": "low/medium/high",
    "required_skills": ["技能1", "技能2"],
    "key_challenges": ["挑战1", "挑战2"]
}}
"""
        response = self.client.call_model(prompt=analysis_prompt)
        try:
            # 使用带重试的解析，失败时会抛出 RoleGenerationError
            result = TaskAnalysis(**self._parse_json_with_retry(response))
            print(f"  任务类型: {result.task_type}")
            print(f"  复杂度: {result.complexity}")
            return result
        except RoleGenerationError as e:
            # 解析彻底失败，将错误上浮给调用方处理
            raise RoleGenerationError(
                f"任务分析失败：{e}。请检查模型输出是否为合法 JSON。",
                raw_response=response
            )

    def generate_team(self, user_task: str) -> TeamConfig:
        """根据任务动态生成角色团队，返回经过验证的团队配置"""
        task_analysis = self.analyze_task(user_task)

        print("\n🏗️ 正在生成专家团队配置...")
        generation_prompt = f"""
用户任务：{user_task}

任务分析结果：
{task_analysis.model_dump_json(indent=2)}

请设计适合完成此任务的专家团队。
"""
        response = self.client.call_model(
            prompt=generation_prompt,
            system_prompt=self.meta_system_prompt
        )
        try:
            return TeamConfig(**self._parse_json_with_retry(response))
        except RoleGenerationError as e:
            raise RoleGenerationError(
                f"团队配置生成失败：{e}。请检查模型是否返回了合法的团队 JSON。",
                raw_response=response
            )

    def generate_reviewer(self, team_config: TeamConfig) -> RoleConfig:
        """根据团队配置动态生成独立的评审角色

        评审角色的元提示词和协作角色的设计哲学不同：
        协作角色追求"互补和创新"，评审角色追求"批判和挑刺"。
        因此使用独立的元提示词，强调怀疑精神、边界测试和逻辑一致性。
        """
        reviewer_meta_prompt = """
            你是一位专门设计"评审角色"的专家。你的任务是根据已有的协作团队配置，
            设计一个独立于该团队的评审角色。

            评审角色的核心职责是对协作成果进行批判性审查，而不是参与创作。
            因此它的设计必须满足以下要求：

            1. 视角独立性：评审角色不能与团队中任何一个角色的专业领域完全重合，
               否则会产生"确认偏误"——倾向于认同自己领域的做法。
            2. 批判性优先：评审角色的 system_prompt 必须强调怀疑精神，
               要求它主动寻找逻辑漏洞、数据矛盾和潜在风险，而不是泛泛地表扬。
            3. 跨领域覆盖：评审角色的专业背景应能覆盖团队中多个角色的交集区域，
               但不深入任何一个单一领域——它需要的是"广度判断力"而非"深度专精"。

            请返回 JSON 格式：
            {
                "name": "评审角色名称",
                "description": "一句话描述该角色的核心价值",
                "expertise": ["专长1", "专长2"],
                "system_prompt": "完整的系统提示词，必须包含角色背景、审查方式、输出格式和约束条件"
            }

            请仅返回 JSON，不要包含任何 Markdown 格式或额外说明。
        """
        review_prompt = f"""
            已有协作团队配置：
            {team_config.model_dump_json(indent=2)}

            请为该团队设计一个独立的评审角色。
        """
        response = self.client.call_model(
            prompt=review_prompt,
            system_prompt=reviewer_meta_prompt
        )
        try:
            return RoleConfig(**self._parse_json_with_retry(response))
        except RoleGenerationError as e:
            raise RoleGenerationError(
                f"评审角色生成失败：{e}",
                raw_response=response
            )


@dataclass
class Role:
    """动态生成的智能体角色"""
    name: str
    description: str
    expertise: List[str]
    system_prompt: str
    client: Any  # 大模型客户端

    # 角色状态
    conversation_history: List[Dict] = field(default_factory=list)

    def think(self, context: str, task: str) -> str:
        """角色基于上下文进行思考并发言"""
        prompt = f"""
当前协作上下文：
{context}

你需要完成的任务：
{task}

请以你的角色身份，基于你的专业背景，提供你的观点或成果。
"""
        response = self.client.call_model(
            prompt=prompt,
            system_prompt=self.system_prompt
        )

        # 记录对话历史
        self.conversation_history.append({
            "context": context,
            "task": task,
            "response": response
        })

        return response

    def _parse_review_json(self, text: str) -> Dict[str, Any]:
        """解析评审 JSON，兼容 Markdown 代码块包裹"""
        import re

        match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text, re.DOTALL)
        clean = match.group(1).strip() if match else text.strip()
        return json.loads(clean)

    def _review_parse_failure(self, error: Exception) -> Dict[str, Any]:
        """显式暴露评审解析失败，避免误判为通过"""
        return {
            "approved": False,
            "score": 0,
            "strengths": [],
            "issues": [f"评审结果解析失败：{error}"],
            "suggestions": ["请检查评审角色输出是否为合法 JSON。"]
        }

    def _parse_review_json_with_retry(self, text: str, max_retries: int = 1) -> Dict[str, Any]:
        """评审 JSON 解析失败时重试一次格式修正"""
        try:
            return self._parse_review_json(text)
        except (json.JSONDecodeError, AttributeError) as e:
            if max_retries <= 0:
                return self._review_parse_failure(e)

            print("  ⚠️ 评审结果 JSON 解析失败，正在请求模型修正格式...")
            fix_prompt = f"""
以下评审 JSON 文本解析失败，错误信息：{e}
请修正后返回合法的 JSON，不要添加任何额外说明。

原始文本：
{text}
"""
            fixed = self.client.call_model(prompt=fix_prompt)
            return self._parse_review_json_with_retry(fixed, max_retries=max_retries - 1)

    def review(self, content: str, criteria: List[str]) -> Dict[str, Any]:
        """角色对内容进行审查"""
        criteria_text = "\n".join(f"- {c}" for c in criteria)
        review_prompt = f"""
请以你的专业视角审查以下内容：

{content}

审查标准：
{criteria_text}

请仅返回 JSON 格式，不要包含任何 Markdown 格式：
{{
    "approved": true,
    "score": 8,
    "strengths": ["优点1", "优点2"],
    "issues": ["问题1", "问题2"],
    "suggestions": ["建议1", "建议2"]
}}
"""
        response = self.client.call_model(
            prompt=review_prompt,
            system_prompt=self.system_prompt
        )
        return self._parse_review_json_with_retry(response)

    def get_profile(self) -> str:
        """获取角色简介"""
        expertise_str = ", ".join(self.expertise) if self.expertise else "通用"
        return f"【{self.name}】{self.description}\n    专长：{expertise_str}"


class CollaborationSession:
    """协作会话：管理多角色协作流程"""

    def __init__(self, client):
        self.client = client
        self.generator = RoleGenerator(client)
        self.team: List[Role] = []
        self.reviewer: Optional[Role] = None
        self.team_config: Optional[TeamConfig] = None
        self.collaboration_log: List[Dict] = []

    def setup(self, user_task: str) -> List[Role]:
        """根据任务初始化团队，并创建独立的评审角色"""
        print(f"\n{'='*60}")
        print(f"📋 任务：{user_task}")
        print(f"{'='*60}\n")

        # 动态生成团队配置——返回的是经过 Pydantic 验证的 TeamConfig 对象
        self.team_config = self.generator.generate_team(user_task)

        if not self.team_config.roles:
            raise RoleGenerationError("未能生成有效团队配置，请检查模型输出。")

        print(f"\n🏢 团队名称：{self.team_config.team_name}")
        print(f"📊 协作模式：{self.team_config.collaboration_mode}\n")
        print("👥 团队成员：")

        # 实例化角色：将 Pydantic 配置对象转化为可执行的 Role 实例
        self.team = []
        for role_cfg in self.team_config.roles:
            role = Role(
                name=role_cfg.name,
                description=role_cfg.description,
                expertise=role_cfg.expertise,
                system_prompt=role_cfg.system_prompt,
                client=self.client
            )
            self.team.append(role)
            print(f"  ✅ {role.get_profile()}")

        # 创建独立的评审角色（通过元提示词动态生成，与协作角色同等质量）
        try:
            review_cfg = self.generator.generate_reviewer(self.team_config)
        except RoleGenerationError:
            # 兜底配置：当动态生成失败时使用，确保审查环节不缺位
            review_cfg = RoleConfig(
                name="独立质量评审员",
                description="从第三方视角对协作成果进行批判性审查",
                expertise=["逻辑审查", "风险识别", "一致性验证"],
                system_prompt="""
                    你是一位严格的独立评审员。你的职责是从第三方的视角审查团队协作成果。

                    审查原则：
                    - 不参与创作，只做评判。你不受团队内部共识的影响。
                    - 优先寻找问题：逻辑漏洞、数据矛盾、遗漏的关键维度。
                    - 评估维度包括：内容完整性、逻辑一致性、专业准确性、实用价值。

                    输出格式：
                    - 给出明确的通过/不通过判定和评分（1-10）。
                    - 列出优点、问题和改进建议，每项必须具体。

                    约束：
                    - 如果发现问题，必须指出具体位置和原因，不能用"整体感觉"代替具体分析。
                    - 即使整体质量很高，也必须至少提出一条可改进之处。
                """.strip()
            )

        self.reviewer = Role(
            name=review_cfg.name,
            description=review_cfg.description,
            expertise=review_cfg.expertise,
            system_prompt=review_cfg.system_prompt,
            client=self.client
        )
        print(f"\n🔍 评审角色：{self.reviewer.get_profile()}")
        print()
        return self.team

    def run_sequential(self, initial_task: str) -> str:
        """顺序协作：角色依次处理任务"""
        context = f"初始任务：{initial_task}"

        for i, role in enumerate(self.team):
            print(f"\n{'='*60}")
            print(f"🎭 轮到 [{role.name}] 发言...")
            print(f"{'='*60}")

            # 根据角色位置分配具体任务
            if i == 0:
                task = "作为第一个发言者，请基于你的专业背景开始处理这个任务。"
            elif i == len(self.team) - 1:
                task = "作为最后一个发言者，请整合前面同事的工作，给出最终成果。"
            else:
                task = "请基于前面同事的工作，从你的专业角度继续推进任务。"

            response = role.think(context, task)

            print(f"\n{response}\n")

            # 更新上下文（工程提示：上下文随角色数量线性增长，
            # 角色较多时可能超出模型窗口或导致注意力稀释。
            # 生产环境应考虑截断策略、摘要压缩或滑动窗口机制）
            context += f"\n\n---\n【{role.name}】的贡献：\n{response}"

            # 记录协作日志
            self.collaboration_log.append({
                "role": role.name,
                "task": task,
                "response": response
            })

        return context

    def run_with_review(self, initial_task: str) -> Dict[str, Any]:
        """带审查的协作：由独立评审角色审查整体成果"""
        # 第一轮：各角色贡献
        result = self.run_sequential(initial_task)

        # 第二轮：由独立的评审角色审查整体成果（职责分离：评审者不参与创作）
        if self.reviewer:
            print(f"\n{'='*60}")
            print(f"🔍 [{self.reviewer.name}] 正在进行最终审查...")
            print(f"{'='*60}")

            review_result = self.reviewer.review(
                result,
                criteria=[
                    "内容完整性",
                    "逻辑一致性",
                    "专业准确性",
                    "实用价值"
                ]
            )

            approved_text = "✅ 通过" if review_result.get("approved") else "❌ 需修改"
            print(f"\n审查结果：{approved_text}")
            print(f"评分：{review_result.get('score', 'N/A')}/10")

            if review_result.get("strengths"):
                print("\n💪 优点：")
                for strength in review_result["strengths"]:
                    print(f"  • {strength}")

            if review_result.get("issues"):
                print("\n⚠️ 发现的问题：")
                for issue in review_result["issues"]:
                    print(f"  • {issue}")

            if review_result.get("suggestions"):
                print("\n💡 改进建议：")
                for suggestion in review_result["suggestions"]:
                    print(f"  • {suggestion}")

            return {
                "final_result": result,
                "review": review_result,
                "collaboration_log": self.collaboration_log
            }

        return {"final_result": result, "collaboration_log": self.collaboration_log}


def main():
    """主函数"""
    print("\n" + "="*60)
    print("🚀 第1章 角色扮演模式 - 动态角色生成器演示")
    print("="*60)

    # 初始化大模型客户端（配套代码提供了多服务商的统一封装）
    client = create_client()

    # 创建协作会话
    session = CollaborationSession(client)

    # 设置任务并组建团队
    task = "设计一个面向老年人的智能健康管理 App 的核心功能"
    try:
        team = session.setup(task)
    except RoleGenerationError as e:
        print(f"\n❌ 团队组建失败：{e}")
        print("请检查模型配置和网络连接后重试。")
        return

    # 执行带审查的协作流程
    result = session.run_with_review(task)

    print("\n" + "="*60)
    print("📝 协作完成！")
    print("="*60)

    print("\n通过这个Demo，我们展示了：")
    print("  1. 如何通过 RoleGenerator 动态生成专家团队")
    print("  2. 如何通过 Pydantic 数据契约保障结构化输出的类型安全")
    print("  3. 如何通过 Role 类为智能体注入不同的'灵魂'")
    print("  4. 如何通过 CollaborationSession 编排多角色协作")
    print("\n这正是 AutoGen、MetaGPT 等框架中'动态群聊'功能的底层实现逻辑。")


if __name__ == "__main__":
    main()
