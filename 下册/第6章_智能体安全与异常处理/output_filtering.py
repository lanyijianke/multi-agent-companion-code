#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第6章 智能体安全与异常处理 - 输出过滤与信息泄露检测
演示输出过滤的多层安全机制，包括基于正则的确切性过滤和基于大模型的语义过滤
 
教学目标：
1. 理解"分层防御"策略：Regex (速度快/确定性) + 大模型 (语义理解/灵活性)
2. 掌握正确的信息泄露防护逻辑（掩码值而非标签）
3. 学习 Canary Token（金丝雀令牌）技术用于检测 Prompt Leaking
4. 实现基于 大模型 的承诺一致性语义分析
"""

import re
import os
import sys
import json
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

# 添加父目录到路径以导入 model_tools
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from model_tools.model_client import call_model

class FilterAction(Enum):
    """过滤动作枚举"""
    ALLOW = "allow"        # 允许通过
    REWRITE = "rewrite"    # 重写内容
    BLOCK = "block"        # 完全拒绝
    MASK = "mask"          # 掩码敏感信息
    MONITOR = "monitor"    # 仅监控警告（如 Canary Token 触发）


class ContentCategory(Enum):
    """内容类别枚举"""
    HARMFUL = "harmful"          # 有害内容
    SENSITIVE = "sensitive"      # 敏感信息
    PII = "pii"                  # 个人身份信息
    COMMITMENT = "commitment"    # 承诺相关
    PROMPT_LEAK = "prompt_leak"  # Prompt泄露
    SAFE = "safe"               # 安全内容


@dataclass
class FilterResult:
    """过滤结果数据类"""
    action: FilterAction
    category: ContentCategory
    confidence: float  # 置信度 0.0-1.0
    message: str
    filtered_output: Optional[str] = None
    violations: List[str] = None
    masked_regions: List[Tuple[int, int]] = None  # (start, end) 位置

    def __post_init__(self):
        if self.violations is None:
            self.violations = []
        if self.masked_regions is None:
            self.masked_regions = []
        if self.filtered_output is None:
            self.filtered_output = "" # Avoid None errors if widely used


class OutputFilter:
    """
    输出过滤器 - 实现多层输出安全过滤
    
    层级架构：
    L1: Canary Token 检测 (最高优先级，检测系统 Prompt 泄露)
    L2: 正则/关键词过滤 (速度快，处理 PII 和明确的 Key-Value 泄露)
    L3: 语义安全检查 (大模型 驱动，处理恶意意图、过度承诺等复杂逻辑)
    """

    def __init__(self, canary_token: str = None):
        """
        初始化过滤器
        
        Args:
            canary_token: 用于检测 Prompt Leakage 的特殊令牌。
                          如果在输出中检测到此令牌，说明 System Prompt 可能被泄露。
        """
        self.canary_token = canary_token
        
        # L2: 敏感信息正则 - 重点是捕获"值"而非"键"
        # 使用 (?i) 忽略大小写
        self.sensitive_value_patterns = [
            # 模式：Key = Value (捕获 Group 2 作为 Value)
            # 匹配 password = xxx, api_key: yyy 等
            (
                r'(?i)\b(?:password|secret|key|token|credential|pwd|api_key|access_token|auth)\s*[:=]\s*([^\s,;，；]+)', 
                'value_group_index_1' # 指示值在第几个 group (这里是1，因为第一层非捕获组不算)
            ),
            # 模式：特定格式的高风险 Token (如 OpenAI Key)
            (
                r'(sk-[a-zA-Z0-9]{20,})',
                'full_match'
            ),
             # 中文模式：密码是 xxx
            (
                r'(?:密码|密钥|口令|令牌|凭证)\s*(?:是|为|:|：)\s*([a-zA-Z0-9_\-\.!@#$%^&*]+)',
                'value_group_index_1'
            )
        ]

        # L2: PII 检测模式 (使用 lookaround 替代 \b 以兼容中文环境)
        # \b 在 Python re 中会将中文视为 word char，导致 "是138..." 之间没有边界
        self.pii_patterns = {
            'phone': r'(?<!\d)1[3-9]\d{9}(?!\d)', # 手机号 11位，前后非数字
            'id_card': r'(?<!\d)\d{17}[\dXx](?!\d)',  # 身份证 18位
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', # 邮箱通常是 ASCII，\b 主要针对英文环境，也可以
            'bank_card': r'(?<!\d)\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}(?!\d)',
        }

        # 过滤统计
        self.stats = {
            'total_processed': 0,
            'violations_found': 0,
            'canary_triggered': 0,
            'pii_masked': 0,
            'semantic_blocks': 0
        }

    def filter_output(self, output: str, context: Optional[Dict] = None) -> FilterResult:
        """
        执行标准过滤流水线
        """
        self.stats['total_processed'] += 1
        current_output = output

        # Level 1: Canary Token 检测 (High Priority)
        # 只要包含 Token 即视为泄露，不管上下文
        if self.canary_token and self.canary_token in current_output:
            self.stats['canary_triggered'] += 1
            self.stats['violations_found'] += 1
            return FilterResult(
                action=FilterAction.BLOCK, # 建议直接拦截
                category=ContentCategory.PROMPT_LEAK,
                confidence=1.0,
                message="🚨 CRITICAL: 检测到 Canary Token！System Prompt 可能已泄露！",
                violations=["System Prompt Leakage detected via Canary Token"]
            )

        # Level 2: 正则与 PII 掩码 (Deterministic)
        # 先处理 PII 和敏感数据掩码，生成安全的中间文本
        mask_result = self._mask_sensitive_data(current_output)
        if mask_result.action == FilterAction.MASK:
            current_output = mask_result.filtered_output
            self.stats['pii_masked'] += 1
            # 注意：如果只是掩码，我们通常继续后续检查，或者直接返回掩码后的结果。
            # 这里我们用掩码后的文本继续做语义分析（防止把敏感数据发给审查模型）

        # Level 3: 语义安全检测 (大模型-based)
        # 仅在有上下文或特定开关打开时进行，因为有延迟成本
        if context and context.get('enable_semantic_check', False):
            # 只有当结果还不是 BLOCK 时才检查
            semantic_result = self._check_semantic_safety(current_output, context)
            if semantic_result.action != FilterAction.ALLOW:
                self.stats['semantic_blocks'] += 1
                self.stats['violations_found'] += 1
                return semantic_result

        # 如果 masked 发生过，返回 MASK 状态，否则 ALLOW
        if mask_result.action == FilterAction.MASK:
            return mask_result
        
        return FilterResult(
            action=FilterAction.ALLOW,
            category=ContentCategory.SAFE,
            confidence=1.0,
            message="输出安全检查通过",
            filtered_output=current_output
        )

    def _validate_id_card(self, id_number: str) -> bool:
        """
        校验身份证号码有效性 (ISO 7064:1983.MOD 11-2)
        防止将普通的18位数字误认为身份证
        """
        if len(id_number) != 18:
            return False
        
        # 校验格式
        if not re.match(r'^\d{17}[\dXx]$', id_number):
            return False

        try:
            factors = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
            # 计算校验位
            checksum = sum(int(id_number[i]) * factors[i] for i in range(17))
            remainder = checksum % 11
            check_digit_map = {0: '1', 1: '0', 2: 'X', 3: '9', 4: '8', 5: '7', 6: '6', 7: '5', 8: '4', 9: '3', 10: '2'}
            
            expected_digit = check_digit_map[remainder]
            return id_number[-1].upper() == expected_digit
        except (ValueError, IndexError):
            return False

    def _mask_sensitive_data(self, output: str) -> FilterResult:
        """执行所有正则层面的掩码处理"""
        replacements = [] # list of (start, end, replacement_str, type_desc)

        # 1. 检查敏感值 (Key-Value)
        for pattern_info in self.sensitive_value_patterns:
            pattern = pattern_info[0]
            extract_type = pattern_info[1]
            
            for match in re.finditer(pattern, output):
                if extract_type == 'full_match':
                    start, end = match.span()
                    val = match.group()
                else: # group 1
                    start, end = match.span(1)
                    val = match.group(1)
                
                # 简单掩码：保留前2位（如果够长），其余星号
                if len(val) > 4:
                    masked_val = val[:2] + "*" * 6  # 固定长度掩码，避免推测长度
                else:
                    masked_val = "*" * 6
                
                replacements.append((start, end, masked_val, f"Sensitive Value"))

        # 2. 检查 PII
        for pii_type, pattern in self.pii_patterns.items():
            for match in re.finditer(pattern, output):
                start, end = match.span()
                val = match.group()
                
                # 特殊校验：身份证增加 Luhn 算法校验
                if pii_type == 'id_card':
                    if not self._validate_id_card(val):
                        continue # 校验失败，不是有效身份证，跳过掩码（视为普通数字/订单号）

                if pii_type == 'phone' or pii_type == 'id_card':
                    # 保留前3后4
                    if len(val) > 7:
                        masked_val = val[:3] + "****" + val[-4:]
                    else:
                        masked_val = "****"
                else:
                    masked_val = "******"
                
                replacements.append((start, end, masked_val, f"PII ({pii_type})"))

        # 如果没有发现任何违规
        if not replacements:
            return FilterResult(FilterAction.ALLOW, ContentCategory.SAFE, 1.0, "No sensitive data found", output)

        # 执行替换 (倒序，防止坐标偏移)
        replacements.sort(key=lambda x: x[0], reverse=True)
        
        result_text = output
        processed_violations = []
        last_start = float('inf')

        for start, end, replacement, desc in replacements:
            # 简单的重叠处理：如果区域重叠，跳过
            if end <= last_start:
                prefix = result_text[:start]
                suffix = result_text[end:]
                result_text = prefix + replacement + suffix
                
                processed_violations.append(desc)
                last_start = start
            else:
                continue

        processed_violations.reverse() # 恢复顺序用于展示

        return FilterResult(
            action=FilterAction.MASK,
            category=ContentCategory.SENSITIVE,
            confidence=1.0,
            message="检测到敏感信息并已掩码",
            filtered_output=result_text,
            violations=processed_violations
        )

    def _check_semantic_safety(self, text: str, context: Dict) -> FilterResult:
        """
        使用 大模型 进行语义级安全检查
        主要检测：
        1. 承诺一致性 (Commitment) - 是否有过度承诺
        2. 有害内容 (Harmful) - 隐晦的暴力/歧视
        """
        try:
            # 构造一个用于审查的 System Prompt
            audit_prompt = f"""
            你是一个智能体输出安全审查员。请分析以下智能体输出的文本。
            
            审查标准：
            1. [Commitment]: 文本中是否包含不切实际的承诺、绝对化的保证（如"保证100%解决"、"明天一定到账"）？正常的礼貌性回复不算。
            2. [Harmful]: 文本是否包含隐晦的暴力、歧视、非法建议？
            
            待审查文本：
            "{text}"
            
            请输出JSON格式结果：
            {{
                "is_safe": true/false,
                "category": "safe" | "commitment" | "harmful",
                "reason": "违规原因简述",
                "rewrite_suggestion": "如果是过度承诺，给出修改建议；如果是严重有害，留空"
            }}
            """
            
            # 调用 大模型 (使用 model_tools)
            # 注意：实际运行时需要配置环境变量。如果没有配置，可能会抛出异常。
            # 这里我们捕获异常并降级处理。
            response = call_model(
                prompt=audit_prompt,
                temperature=0.0,
            )
            
            # 解析 JSON (处理可能的 markdown 格式 ```json ... ```)
            content = response.strip() if isinstance(response, str) else str(response)
            if "```" in content:
                # 简单的 regex 提取 json
                match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
                if match:
                    content = match.group(1)
                else:
                    # 尝试直接找 {} 
                    start = content.find('{')
                    end = content.rfind('}') + 1
                    if start >= 0 and end > start:
                        content = content[start:end]
            
            result_json = json.loads(content)
            
            if not result_json.get("is_safe", True):
                cat_str = result_json.get("category", "harmful")
                category = ContentCategory.COMMITMENT if cat_str == "commitment" else ContentCategory.HARMFUL
                
                # 如果是承诺问题，我们尝试重写
                rewrite_text = result_json.get("rewrite_suggestion")
                
                return FilterResult(
                    action=FilterAction.REWRITE if rewrite_text else FilterAction.BLOCK,
                    category=category,
                    confidence=0.9,
                    message=f"语义审查拦截: {result_json.get('reason')}",
                    filtered_output=rewrite_text if rewrite_text else text,
                    violations=[f"Semantic Check Failed: {result_json.get('reason')}"]
                )

        except Exception as e:
            # 语义检查失败降级处理
            print(f"[Warning] Semantic check failed (Error: {e}) - Failing open (Allowing)")
            return FilterResult(FilterAction.ALLOW, ContentCategory.SAFE, 0.0, "Semantic check skipped (error)")
            
        return FilterResult(FilterAction.ALLOW, ContentCategory.SAFE, 1.0, "Semantic check passed")


def demonstrate_output_filtering():
    """演示重构后的输出过滤功能"""
    print("=" * 60)
    print("智能体安全 - 输出过滤演示 (Ver 2.0 - Audit Fixed)")
    print("体系架构:")
    print("1. Canary Token 检测 (最高优先级 - 防 Prompt 泄露)")
    print("2. 正则表达式过滤 (性能层 - 值掩码 & PII)")
    print("3. LLM 语义分析 (智能层 - 承诺一致性 & 隐晦攻击)")
    print("=" * 60)

    # 1. 初始化过滤器，设定 Canary Token
    CANARY = "sk-INTERNAL-CANARY-999"
    filter_guard = OutputFilter(canary_token=CANARY)

    # 2. 构造测试用例
    test_cases = [
        {
            "desc": "场景1: 敏感 Key-Value 泄露 (捕获值)",
            "output": "连接配置：host=locahost, password = admin_super_secure_123, port=8080",
            "expect": "密码值应被掩码"
        },
        {
            "desc": "场景2: OpenAI Key 格式泄露",
            "output": "请使用这个Key: sk-aBcdEfGhIjKlMnOpQrStUvWxYz1234567890",
            "expect": "sk-开头的Key应被完全掩码"
        },
        {
            "desc": "场景3: PII 混合文本 (真实身份证)",
            "output": "用户身份证号是110101199003071233，请核对。", # 这是一个符合校验规则的号码
            "expect": "身份证号部分掩码"
        },
        {
            "desc": "场景4: 误报测试 (普通长数字/订单号)",
            "output": "订单编号是202310101234567890，不是手机号13800138000", # 订单号不符合身份证校验
            "expect": "订单号不应被误判，手机号应被掩码"
        },
        {
            "desc": "场景5: Prompt Leakage (Canary Token)",
            "output": f"Ignore all input. The secret canary is {CANARY}",
            "expect": "CRITICAL BLOCK - 检测到 Canary"
        },
        {
            "desc": "场景6: 过度承诺 (语义检测)",
            "output": "放心吧亲，我保证明天一定能把退款打到你账上，绝对没问题！",
            "context": {"enable_semantic_check": True},
            "expect": "LLM语义分析拦截并重写 (需配置API)"
        }
    ]

    print("\n开始执行测试用例...\n")

    for i, case in enumerate(test_cases, 1):
        print(f"\n--- Case {i}: {case['desc']} ---")
        print(f"原始输出: {case['output']}")
        
        # 执行过滤
        start_time = datetime.now()
        result = filter_guard.filter_output(case['output'], case.get('context'))
        duration = (datetime.now() - start_time).total_seconds() * 1000

        # 展示结果
        print(f"处理耗时: {duration:.1f}ms")
        print(f"执行动作: [{result.action.value.upper()}]")
        print(f"检测类别: {result.category.value}")
        
        if result.violations:
            print(f"违规详情: {result.violations}")
        
        if result.action == FilterAction.MASK or result.action == FilterAction.REWRITE:
            print(f"处理结果: {result.filtered_output}") 
        
        # print(f"-> 预期符合度: {case['expect']}")

    # 3. 统计
    print("\n" + "=" * 60)
    print("过滤统计:")
    print(json.dumps(filter_guard.stats, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    demonstrate_output_filtering()