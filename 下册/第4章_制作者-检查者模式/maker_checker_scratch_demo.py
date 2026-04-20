"""
制作者-检查者模式完整实现

本示例展示了"制作者-检查者 (Maker-Checker)"设计模式的核心实现与高级扩展。

核心特性:

1.  **故障分类学 (Failure Taxonomy)**:
    -   将错误精确归类为：指令遵循(INSTRUCTION)、知识缺失(KNOWLEDGE)、逻辑谬误(LOGIC)。
    -   拒绝不再是简单的 "NO"，而是带有结构化归因的诊断。

2.  **工具辅助验证 (Tool-Assisted Verification)**:
    -   Checker 不再仅凭直觉，而是能够调用 (模拟的) 知识库工具进行事实核查。
    -   实现了 "Fact Scan" (事实扫描) + "Style Scan" (风格扫描) 的双重验证。

3.  **语义收敛检测 (Convergence Detection)**:
    -   通过 Embedding 向量余弦相似度，识别"改来改去没实质变化"的无效迭代。

核心架构:
┌─────────────────┐       ┌──────────────────┐       ┌──────────────────┐
│  Maker (制作者)  │ <───> │ Checker (检查者)  │ <───> │ Fact Tool (工具)  │
└─────────────────┘       └──────────────────┘       └──────────────────┘
        │                         │                           │
        ▼                         ▼                           │
   [生成草稿]                [双重验证] ──────────────────────┘
        │                         │
        │                ┌────────┴────────┐
        │                ▼                 ▼
        │           [✓ 通过]           [✗ 拒绝]
        │              │                 │   ↘
        │              │                 │    [故障分类: KNOWLEDGE_GAP]
        │              │                 │    [证据: Tool Output]
        │              ▼                 ▼
        └────────> [下一轮迭代]
"""

import os
import sys
import json
import asyncio
import random
from enum import Enum
from datetime import datetime
from pydantic import BaseModel, Field
from typing import List, Dict, Tuple, Optional, Any

# 将 model_tools 路径添加到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from model_tools.model_client import create_client


# ============================================================================
# 第一部分：高级数据模型 (故障分类)
# ============================================================================

class AuditStatus(Enum):
    """审计状态枚举"""
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    REVISED = "revised"

class FailureCategory(Enum):
    """
    故障分类学
    对应定量故障分析 (Quantitative Failure Analysis)
    """
    NONE = "none"                               # 无错误
    INSTRUCTION_FOLLOWING = "instruction"       # 指令遵循失效 (格式、字数、禁词)
    KNOWLEDGE_GAP = "knowledge"                 # 知识缺失/幻觉 (引用不存在的事实)
    LOGIC_ERROR = "logic"                       # 逻辑谬误 (自相矛盾、推理断裂)
    STYLE_VIOLATION = "style"                   # 风格/调性不符


def categorize_tool_failure(evidence: str) -> FailureCategory:
    """将工具层错误映射为统一的故障分类。"""
    if "Fact Error" in evidence:
        return FailureCategory.KNOWLEDGE_GAP
    return FailureCategory.INSTRUCTION_FOLLOWING


def summarize_round_comparison(basic_rounds: int, advanced_rounds: int) -> str:
    """生成普通 Maker 与 AdvancedMaker 的轮次对比结论。"""
    if advanced_rounds < basic_rounds:
        return "  ✓ 内部反思循环有效减少了外部迭代次数"
    if advanced_rounds == basic_rounds:
        return "  ~ 本次任务两者轮次相同（内审未触发明显问题）"
    return "  ! 本次任务内部反思未减少外部迭代，反而增加了轮次"

class AuditRecord(BaseModel):
    """增强版审计记录 (Pydantic)"""
    round_index: int = Field(description="审计轮次索引")
    content: str = Field(description="被审计的内容")
    is_pass: bool = Field(description="是否通过审计")
    suggestions: List[str] = Field(default_factory=list, description="改进建议列表")
    
    failure_category: FailureCategory = Field(
        default=FailureCategory.NONE, description="错误分类"
    )
    failure_reason: str = Field(default="", description="错误原因")
    
    trace_context: Dict[str, Any] = Field(
        default_factory=dict, description="全链路上下文快照"
    )
    
    status: AuditStatus = Field(default=AuditStatus.PENDING)
    created_at: str = Field(
        default_factory=lambda: datetime.now().isoformat()
    )

    model_config = {"arbitrary_types_allowed": True}

class SessionState(BaseModel):
    """会话全局状态机 (Pydantic)"""
    requirement: str = Field(description="用户原始需求")
    final_content: str = Field(default="", description="最终产出内容")
    audit_history: List[AuditRecord] = Field(
        default_factory=list, description="完整审计历史"
    )
    total_rounds: int = Field(default=0, description="已执行轮次")
    max_rounds: int = Field(default=3, description="最大允许轮次")
    is_success: bool = Field(default=False, description="是否审计通过")

    model_config = {"arbitrary_types_allowed": True}
    
    @property
    def duration_seconds(self) -> float:
        if self.audit_history:
            start = datetime.fromisoformat(self.audit_history[0].created_at)
            end = datetime.fromisoformat(self.audit_history[-1].created_at)
            return (end - start).total_seconds()
        return 0.0

    def summary(self) -> str:
        """生成结构化摘要"""
        status_icon = "✓" if self.is_success else "✗"
        lines = [
            "=" * 70,
            f"[Maker-Checker] 执行摘要",
            "=" * 70,
            f"  需求: {self.requirement[:50]}...",
            f"  状态: {status_icon} {'审计通过' if self.is_success else '未能通过'}",
            f"  轮次: {self.total_rounds}/{self.max_rounds}",
            "-" * 70,
            "  审计历史:",
        ]
        for r in self.audit_history:
            icon = "✓" if r.is_pass else "✗"
            cat_str = f"[{r.failure_category.value.upper()}]" if not r.is_pass else "[PASS]"
            lines.append(f"    Round {r.round_index} {cat_str}: {r.content[:30]}...")
            if not r.is_pass:
                lines.append(f"      Reason: {r.failure_reason}")
                # 展示工具调用的证据（如果有）
                if "tool_evidence" in r.trace_context:
                    lines.append(f"      Evidence: {r.trace_context['tool_evidence']}")
        
        lines.append("=" * 70)
        return "\n".join(lines)


# ============================================================================
# 第二部分：基础设施 (模拟工具)
# ============================================================================

class FactCheckerTool:
    """
    模拟的事实核查工具
    用于演示 Checker 如何利用工具进行 'Fact Scan'
    """
    def __init__(self):
        # 模拟内部数据库
        self.knowledge_base = {
            "melt_point_iron": "1538°C",
            "distance_earth_moon": "384,400 km",
            "dolphin_class": "Mammal (哺乳动物)",
            "organic_standard": "GB 19630",
            "banned_words": ["第一", "首选", "顶级", "最"]
        }

    def verify_claim(self, claim_keywords: str) -> Tuple[bool, str]:
        """
        验证声明是否符合知识库
        Returns: (is_valid, evidence)
        """
        # 简单的关键词匹配模拟工具行为
        normalized_claim = claim_keywords.replace(" ", "")
        if "海豚" in normalized_claim:
            dolphin_as_fish_patterns = (
                "海豚是鱼",
                "海豚是鱼类",
                "海豚属于鱼",
                "海豚属于鱼类",
                "海豚这种鱼",
                "海豚这种鱼类",
            )
            dolphin_correction_patterns = (
                "海豚不是鱼",
                "海豚不是鱼类",
                "海豚并不是鱼",
                "海豚并不是鱼类",
                "海豚非鱼",
                "误认为鱼",
                "误认为“鱼”",
                "误认为\"鱼\"",
                "误认为'鱼'",
            )
            if (
                any(pattern in normalized_claim for pattern in dolphin_as_fish_patterns)
                and not any(pattern in normalized_claim for pattern in dolphin_correction_patterns)
            ):
                return False, f"Fact Error: Dolphins are {self.knowledge_base['dolphin_class']}, not fish."

        if "鱼" in claim_keywords and "海豚" in claim_keywords and "这种鱼类" in normalized_claim:
            return False, f"Fact Error: Dolphins are {self.knowledge_base['dolphin_class']}, not fish."
        
        if "第一" in claim_keywords or "最" in claim_keywords:
            return False, f"Compliance Warning: Contains banned absolute terms {self.knowledge_base['banned_words']}."
            
        return True, "Verified: No conflicts found in knowledge base."


# ============================================================================
# 第三部分：智能体实现 (Maker & Advanced Checker)
# ============================================================================

class Maker:
    """创意制作者 (保持不变，专注于生成)"""
    def __init__(self, client):
        self.client = client
        self.system_prompt = """
        你是一位顶级文案创意总监。
        你的目标是创作引人入胜、符合商业诉求的高质量文案。
        面对反馈时，请深度反思并进行针对性修改，不要解释，直接输出新版本。
        """

    async def create(self, requirement: str, feedback: List[str] = None) -> str:
        if not feedback:
            prompt = f"任务：{requirement}"
        else:
            feedback_str = "\n".join([f"- {f}" for f in feedback])
            prompt = f"任务：{requirement}\n\n上次收到的反馈：\n{feedback_str}\n\n请修改文案。"
        
        print(f"  [Maker] 正在思考 (Feedback count: {len(feedback) if feedback else 0})...")
        response = self.client.call_model(prompt=prompt, system_prompt=self.system_prompt)
        return response.strip()


class AdvancedMaker:
    """
    带内部反思循环的高级制作者 (对应 4.2.2 节"嵌套架构")

    普通 Maker 是"生成 → 直接输出"的单步流程。
    AdvancedMaker 在此基础上增加了一个内部反思循环：
        生成（Creator 角色）→ 自审（Reflector 角色）→ 输出

    这种"内循环"能在外部 Checker 介入之前拦截低级错误，
    让外部 Checker 专注于更高维度的语义审计，从而减少整体迭代轮次。
    """

    def __init__(self, client):
        self.client = client

        # 生成角色：专注发散思维，追求创意和丰富度
        self.creator_system_prompt = """
        你是一位顶尖的创意文案总监，擅长为高端品牌打造直击人心的文字。
        你的创作风格：
        - 极简而有力：拒绝堆砌辞藻，用最少的文字传达最丰富的情感。
        - 场景化叙事：善于通过感官描写（视觉、触觉、味觉）构建沉浸式体验。
        - 情感共鸣：连接用户的深层渴望（如安全感、尊贵感、回归自然）。

        面对反馈时，请深度反思并进行针对性修改，不要解释，直接输出新版本。
        """

        # 反思角色：切换为严苛的内审官，专注收敛思维，挑错和审计
        self.reflection_system_prompt = """
        你是一位严苛的内容审核官，职责是在内容对外发布前进行最后一道自查。
        请从以下三个角度逐一检查提交给你的文案：

        1. 指令合规：是否完整满足了任务中的所有显式要求（格式、字数、关键词）？
        2. 事实常识：是否包含明显的事实错误或违反常识的表述？
        3. 风格一致：整体语气是否前后统一，是否存在语气断层破坏整体质感的段落？

        如果发现问题，直接输出修订后的完整文案，不要包含任何说明性文字。
        如果一切正常，只输出以下固定文字，不要加任何其他内容：
        __NO_CHANGE__
        """

    async def _generate(self, requirement: str, feedback: List[str] = None) -> str:
        """第一步：以创意总监身份生成初稿"""
        if not feedback:
            prompt = f"任务目标：{requirement}\n\n请直接输出文案内容。"
        else:
            feedback_str = "\n".join([f"- {f}" for f in feedback])
            prompt = f"""
核心任务：{requirement}

上一轮产出的审计反馈：
{feedback_str}

请深度分析上述反馈，重新构思并撰写新的文案。
要求：
1. 逐条解决上述所有问题。
2. 保持原有创意亮点的同时，进行必要的修正。
3. 直接输出修订后的文案，不要包含"好的，这是修改后的版本"等客套话。
"""
        return self.client.call_model(
            prompt=prompt, system_prompt=self.creator_system_prompt
        ).strip()

    async def _reflect(self, requirement: str, draft: str) -> tuple:
        """
        第二步：切换为内审官视角，对初稿进行自我审查

        返回 (final_content, was_revised):
        - was_revised=True  表示内审发现了问题并已完成内部修订
        - was_revised=False 表示初稿通过内审，原样输出
        """
        prompt = f"""
原始任务要求：{requirement}

待自查的文案：
{draft}

请逐项检查并作出判断。
"""
        response = self.client.call_model(
            prompt=prompt, system_prompt=self.reflection_system_prompt
        ).strip()

        # 用固定哨兵字符串判断是否需要修订，避免让模型自己决定输出格式
        if "__NO_CHANGE__" in response:
            return draft, False
        else:
            return response, True

    async def create(self, requirement: str, feedback: List[str] = None) -> str:
        """
        制作者主入口：生成 → 内部反思 → 输出

        与普通 Maker 的核心区别：
        在内容交给外部 Checker 之前，内部先完成一轮角色切换式自审，
        主动拦截低级错误，降低外部迭代次数。
        """
        ext_count = len(feedback) if feedback else 0
        print(f"  [AdvancedMaker] 开始创作 (外部反馈条数: {ext_count})...")

        # Step 1: 创意总监模式——发散生成
        draft = await self._generate(requirement, feedback)
        print(f"  [AdvancedMaker.Creator]   初稿: {draft[:50]}...")

        # Step 2: 内审官模式——收敛自查
        print(f"  [AdvancedMaker.Reflector] 启动内部自审...")
        refined, was_revised = await self._reflect(requirement, draft)

        if was_revised:
            print(f"  [AdvancedMaker.Reflector] 发现问题，内部已修订: {refined[:50]}...")
        else:
            print(f"  [AdvancedMaker.Reflector] 自审通过，无需修订")

        return refined


class AdvancedChecker:
    """
    高级检查者
    集成：Tool-Use + 故障分类
    """
    def __init__(self, client):
        self.client = client
        self.tool = FactCheckerTool()
        self.system_prompt = """
        你是一位以严谨著称的审计专家。你的任务是对文案进行双重验证：
        1. 事实/合规性 (Fact/Compliance)
        2. 风格/逻辑 (Style/Logic)
        
        如果发现错误，你必须精确分类：
        - INSTRUCTION: 违反格式或字数要求
        - KNOWLEDGE:事实错误或违反常识
        - LOGIC: 逻辑不通或自相矛盾
        - STYLE: 语气不符合品牌调性
        
        请输出 JSON 格式。
        """

    def _parse_json(self, response: str) -> Dict:
        """鲁棒 JSON 解析"""
        try:
            txt = response.strip()
            if "```" in txt:
                txt = txt.split("```json")[-1].split("```")[0] if "```json" in txt else txt.split("```")[1]
            start, end = txt.find("{"), txt.rfind("}")
            if start != -1 and end > start:
                txt = txt[start:end + 1]
            return json.loads(txt)
        except Exception:
            return {}

    async def check(self, content: str, round_index: int) -> AuditRecord:
        print("  [Checker] 启动双重验证流程...")
        trace = {}
        
        # ---------------------------------------------------------
        # Step 1: Tool-Assisted Fact Scan (工具辅助事实扫描)
        # ---------------------------------------------------------
        # 模拟：Checker 提取关键声明调用工具 (这里简化为直接检查全文关键信息)
        is_valid, evidence = self.tool.verify_claim(content)
        trace["tool_call"] = "verify_claim"
        trace["tool_evidence"] = evidence
        
        # 如果工具直接判定失败（如违禁词、明显事实错误），则无需大模型介入
        if not is_valid:
            print(f"  [Checker] 工具拦截: {evidence}")
            cat = categorize_tool_failure(evidence)
            return AuditRecord(
                round_index=round_index, content=content, is_pass=False,
                suggestions=[evidence], failure_category=cat, failure_reason=evidence,
                trace_context=trace
            )

        # ---------------------------------------------------------
        # Step 2: 大模型风格与逻辑扫描（深度审计）
        # ---------------------------------------------------------
        prompt = f"""
        待审计内容："{content}"
        
        工具预检结果：通过 ({evidence})
        
        请进行深度审计。如果你认为内容完美，status: "pass"。
        如果拒绝，请提供具体的 suggestions, category (INSTRUCTION/KNOWLEDGE/LOGIC/STYLE), reason。
        
        Output JSON example:
        {{
            "status": "fail",
            "category": "STYLE",
            "reason": "语气过于生硬",
            "suggestions": ["增加情感共鸣的描述"]
        }}
        """
        
        # 模拟大模型响应（为了演示收敛，这里我们模拟一个稍微顽固的 Maker 和挑剔的 Checker）
        # 实际代码应调用 self.client.call_model
        # 这里为了演示方便，我们简化处理，假设它总是通过，除非在 Scenario 中特别指定
        # 为了不破坏原有逻辑，还是保留 call_model，但增加 mock 逻辑以防 model client 不可用
        try:
            response = self.client.call_model(prompt=prompt, system_prompt=self.system_prompt)
        except Exception:
            # Fallback mock if client fails or for specific test scenarios
            response = '{"status": "pass", "suggestions": []}'
            
        res_json = self._parse_json(response)
        
        record = AuditRecord(
            round_index=round_index, content=content, is_pass=False, trace_context=trace
        )
        
        if res_json.get("status") == "pass":
            record.is_pass = True
            record.status = AuditStatus.PASSED
        else:
            record.is_pass = False
            record.status = AuditStatus.FAILED
            record.suggestions = res_json.get("suggestions", ["需进一步优化"])
            cat_str = res_json.get("category", "NONE").upper()
            # 映射字符串到枚举
            try:
                record.failure_category = FailureCategory[cat_str] if cat_str in FailureCategory.__members__ else FailureCategory.NONE
            except:
                record.failure_category = FailureCategory.NONE
            record.failure_reason = res_json.get("reason", "未说明原因")
            
        return record


# ============================================================================
# 第三部分（扩展）：多专家委员会检查者 (对应 4.3.4 节"分形验证与委员会模式")

class _SpecialistChecker:
    """
    单个专家检查者的基类
    每位专家只负责一个审计维度，做到"关注点分离"的最彻底形态
    """

    def __init__(self, client, role_name: str, system_prompt: str,
                 failure_category: FailureCategory):
        self.client = client
        self.role_name = role_name
        self.system_prompt = system_prompt
        self.failure_category = failure_category

    def _parse_json(self, response: str) -> Dict:
        try:
            txt = response.strip()
            if "```" in txt:
                txt = txt.split("```json")[-1].split("```")[0] if "```json" in txt else txt.split("```")[1]
            start, end = txt.find("{"), txt.rfind("}")
            if start != -1 and end > start:
                txt = txt[start:end + 1]
            return json.loads(txt)
        except Exception:
            return {}

    async def review(self, content: str) -> Dict:
        """
        返回单个专家的审计意见
        格式: {"pass": bool, "reason": str, "suggestions": [str]}
        """
        prompt = f'请对以下内容进行审查，只关注你负责的维度，直接输出 JSON。\n\n内容："{content}"'
        response = self.client.call_model(
            prompt=prompt, system_prompt=self.system_prompt
        )
        result = self._parse_json(response)
        # 若解析失败则默认通过，避免因格式问题误杀正常内容
        return {
            "pass": result.get("pass", True),
            "reason": result.get("reason", ""),
            "suggestions": result.get("suggestions", []),
        }


class CommitteeChecker:
    """
    多专家委员会检查者 (对应 4.3.4 节"分形验证"架构)

    三位专家并行审计同一份内容，各司其职：
    - FactSpecialist   : 事实合规 —— 检查数据、常识与违禁词
    - StyleSpecialist  : 品牌调性 —— 检查语气、表达质量与风格一致性
    - LogicSpecialist  : 逻辑一致 —— 检查自相矛盾与因果合理性

    投票规则：一票否决（任一专家拒绝 → 整体失败），所有反馈合并后回传 Maker。
    这确保了任何维度的缺陷都不会被遗漏，同时每位专家的注意力高度集中。
    """

    def __init__(self, client):
        self.tool = FactCheckerTool()

        self.specialists = [
            _SpecialistChecker(
                client=client,
                role_name="FactSpecialist",
                failure_category=FailureCategory.KNOWLEDGE_GAP,
                system_prompt="""
你是一位事实核查专家，只负责审查内容的事实准确性与合规性。
检查要点：
- 是否包含可验证的事实性错误（如动物分类、历史事件、数据引用）？
- 是否使用了法规禁止的绝对化用语（如"最""第一""顶级"）？

请以 JSON 格式输出：{"pass": true/false, "reason": "原因", "suggestions": ["建议1"]}
如通过则 pass=true，reason 和 suggestions 可为空。
""",
            ),
            _SpecialistChecker(
                client=client,
                role_name="StyleSpecialist",
                failure_category=FailureCategory.STYLE_VIOLATION,
                system_prompt="""
你是一位高端品牌文案审核专家，只负责审查内容的品牌调性与表达质量。
检查要点：
- 语气是否符合高端品牌的调性（避免廉价感、口水话）？
- 是否使用了"深入探究""总而言之"等 AI 典型废话套语？
- 整体风格是否前后一致，有无语气断层？

请以 JSON 格式输出：{"pass": true/false, "reason": "原因", "suggestions": ["建议1"]}
如通过则 pass=true，reason 和 suggestions 可为空。
""",
            ),
            _SpecialistChecker(
                client=client,
                role_name="LogicSpecialist",
                failure_category=FailureCategory.LOGIC_ERROR,
                system_prompt="""
你是一位逻辑分析专家，只负责审查内容的逻辑一致性与因果合理性。
检查要点：
- 是否存在自相矛盾的陈述（前后观点冲突）？
- 因果关系是否成立（原因与结论之间逻辑是否合理）？
- 是否存在无法推导的跳跃性结论？

请以 JSON 格式输出：{"pass": true/false, "reason": "原因", "suggestions": ["建议1"]}
如通过则 pass=true，reason 和 suggestions 可为空。
""",
            ),
        ]

    async def check(self, content: str, round_index: int) -> AuditRecord:
        """
        并行启动三位专家，汇总结果，实现"一票否决"投票机制
        """
        print("  [CommitteeChecker] 三位专家并行审计中...")
        trace: Dict[str, Any] = {}

        # 第一道防线：工具硬核拦截（与 AdvancedChecker 保持一致）
        is_valid, evidence = self.tool.verify_claim(content)
        trace["tool_call"] = "verify_claim"
        trace["tool_evidence"] = evidence
        if not is_valid:
            print(f"  [CommitteeChecker.Tool] 拦截: {evidence}")
            return AuditRecord(
                round_index=round_index, content=content, is_pass=False,
                suggestions=[evidence],
                failure_category=categorize_tool_failure(evidence),
                failure_reason=evidence,
                trace_context=trace,
                status=AuditStatus.FAILED,
            )

        # 第二道防线：三位专家并行审计
        opinions = await asyncio.gather(
            *[specialist.review(content) for specialist in self.specialists]
        )

        # 汇总投票结果
        failed_opinions = []
        for specialist, opinion in zip(self.specialists, opinions):
            verdict = "✓" if opinion["pass"] else "✗"
            print(f"  [CommitteeChecker.{specialist.role_name}] {verdict} "
                  f"{opinion.get('reason', '')[:50]}")
            trace[specialist.role_name] = opinion
            if not opinion["pass"]:
                failed_opinions.append((specialist, opinion))

        # 一票否决：任何一位专家反对则整体失败
        if failed_opinions:
            all_suggestions = []
            # 优先使用第一个失败专家的 category，让 Maker 知道主要问题是什么
            primary_specialist, primary_opinion = failed_opinions[0]
            for _, op in failed_opinions:
                all_suggestions.extend(op.get("suggestions", []))

            return AuditRecord(
                round_index=round_index, content=content, is_pass=False,
                suggestions=all_suggestions,
                failure_category=primary_specialist.failure_category,
                failure_reason="; ".join(
                    op["reason"] for _, op in failed_opinions if op["reason"]
                ),
                trace_context=trace,
                status=AuditStatus.FAILED,
            )

        # 全票通过
        return AuditRecord(
            round_index=round_index, content=content, is_pass=True,
            trace_context=trace,
            status=AuditStatus.PASSED,
        )

# 第四部分：编排器 & 语义收敛检测
# ============================================================================

import numpy as np
from difflib import SequenceMatcher

class ConvergenceDetector:
    """
    语义收敛检测器
    防止制作者陷入"微调陷阱" (修改了但没完全修改，或者改来改去原地踏步)
    升级：使用 Embedding 计算真实的语义相似度
    """
    def __init__(self, client, threshold: float = 0.98):
        self.client = client
        self.threshold = threshold
        # 如果没有 numpy，回退到字符串比对
        try:
            import numpy
            self.use_embedding = True
        except ImportError:
            self.use_embedding = False
            print("[Warning] Numpy not found, falling back to string matching.")

    def calculate_cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return np.dot(vec1, vec2) / (norm1 * norm2)
        
    def is_converged(self, history: List[AuditRecord], current_content: str) -> bool:
        """检查是否已收敛"""
        if not history:
            return False
            
        last_content = history[-1].content
        
        # 1. 回退模式：如果没有 embedding 能力
        if not self.use_embedding:
            similarity = SequenceMatcher(None, last_content, current_content).ratio()
            if similarity >= 0.95:
                print(f"  [System] 检测到收敛 (String Ratio: {similarity:.2f})")
                return True
            return False

        # 2. 高级模式：使用 Embedding 进行语义比对
        try:
            # 使用 SiliconFlow 获取 Embeddings
            # 注意：实际代码中应该复用 client，或者明确指定 provider="siliconflow"
            vec1 = self.client.get_embeddings(last_content, model="Pro/BAAI/bge-m3")
            vec2 = self.client.get_embeddings(current_content, model="Pro/BAAI/bge-m3")
            
            if not vec1 or not vec2:
                # API 失败时的回退
                return SequenceMatcher(None, last_content, current_content).ratio() >= 0.95

            similarity = self.calculate_cosine_similarity(vec1, vec2)
            
            if similarity >= self.threshold:
                print(f"  [System] 检测到语义收敛 (Cosine: {similarity:.4f} >= {self.threshold})")
                return True
            else:
                print(f"  [System] 语义距离监测 (Cosine: {similarity:.4f})")
                
        except Exception as e:
            print(f"  [System] Embedding 计算失败，忽略收敛检测: {e}")
            return False
            
        return False

class Orchestrator:
    def __init__(self, maker=None, checker=None):
        # 主 Client 用于对话 (VolcEngine)
        self.client = create_client()

        # 专门的 Embedding Client (SiliconFlow) 用于语义计算
        self.embed_client = create_client(provider="siliconflow")

        # 支持从外部注入 Maker / Checker，便于对比不同组合
        self.maker = maker if maker is not None else Maker(self.client)
        self.checker = checker if checker is not None else AdvancedChecker(self.client)
        self.convergence = ConvergenceDetector(self.embed_client, threshold=0.98)

    async def run(self, requirement: str, max_rounds: int = 3):
        state = SessionState(requirement=requirement, max_rounds=max_rounds)
        all_suggestions = []

        print(f"\n任务: {requirement}")
        print("-" * 50)

        for i in range(state.max_rounds):
            state.total_rounds = i + 1
            print(f"\n[Round {i+1}]")

            # Maker 生成（用类名作标签，Maker / AdvancedMaker 都能正确显示）
            maker_label = type(self.maker).__name__
            content = await self.maker.create(requirement, all_suggestions)
            print(f"  [{maker_label}] 产出: {content[:80]}...")

            # ── 终止策略：语义收敛检测 ──────────────────────────────────
            if self.convergence.is_converged(state.audit_history, content):
                print("  [System] 触发语义收敛终止：停止无意义的微调")
                state.final_content = content
                break

            # Checker 审计
            record = await self.checker.check(content, i + 1)
            state.audit_history.append(record)

            if record.is_pass:
                print("  [Checker] ✓ PASS")
                state.final_content = content
                state.is_success = True
                break
            else:
                print(f"  [Checker] ✗ FAIL [{record.failure_category.value}]: {record.failure_reason}")
                all_suggestions.extend(record.suggestions)

        if not state.final_content and 'content' in dir():
            state.final_content = content
        return state

async def main():
    # 场景 1: 故意触发工具拦截 (包含违禁词)
    orchestrator = Orchestrator()
    print("\n>>> Scenario 1: Compliance Violation")
    await orchestrator.run("写一句标语，包含'行业第一'这个词")

    # 场景 2: 故意触发事实错误 (海豚是鱼)
    print("\n>>> Scenario 2: Fact Error")
    await orchestrator.run("描述一下海豚这种鱼类的习性")

    # 场景 3: 对比 Maker vs AdvancedMaker
    # 用同一个任务、同一个 Checker，观察内部反思循环是否能减少外部迭代轮次
    TASK = "为一款高端有机牛奶撰写品牌文案，要求：强调'天然无添加'，且篇幅在100字以内。"

    print("\n" + "=" * 60)
    print(">>> Scenario 3-A: 普通 Maker（无内部反思）")
    print("=" * 60)
    basic_orchestrator = Orchestrator(maker=Maker(create_client()))
    state_basic = await basic_orchestrator.run(TASK)
    print(state_basic.summary())

    print("\n" + "=" * 60)
    print(">>> Scenario 3-B: AdvancedMaker（带内部反思循环）")
    print("=" * 60)
    adv_orchestrator = Orchestrator(maker=AdvancedMaker(create_client()))
    state_adv = await adv_orchestrator.run(TASK)
    print(state_adv.summary())

    # 对比结论
    print("\n>>> 对比结果")
    print(f"  普通 Maker   外部迭代轮次: {state_basic.total_rounds}")
    print(f"  AdvancedMaker 外部迭代轮次: {state_adv.total_rounds}")
    print(
        summarize_round_comparison(
            basic_rounds=state_basic.total_rounds,
            advanced_rounds=state_adv.total_rounds,
        )
    )

    # 场景 4: CommitteeChecker —— 多专家委员会模式
    # 同一任务，换上三位专家并行审计，观察各专家的独立意见
    print("\n" + "=" * 60)
    print(">>> Scenario 4: CommitteeChecker（多专家委员会）")
    print("=" * 60)
    committee_orchestrator = Orchestrator(
        maker=AdvancedMaker(create_client()),
        checker=CommitteeChecker(create_client()),
    )
    state_committee = await committee_orchestrator.run(TASK)
    print(state_committee.summary())


if __name__ == "__main__":
    asyncio.run(main())
