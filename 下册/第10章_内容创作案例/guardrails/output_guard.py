"""
输出护栏模块

在内容创作完成后，对生成的文章进行安全和质量检查。
支持两种模式：
1. 规则检查（快速、低成本）
2. 大模型 自检（深度、高质量）

设计理念：
- 多层防护：先用规则快速过滤，再用 大模型 深度检查
- 可配置：检查项和阈值可根据业务需求调整
- 自我修正：发现问题时可触发修正流程
"""

import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field


@dataclass
class OutputGuard:
    """
    输出护栏
    
    检查生成的内容是否安全、合规、高质量。
    
    检查维度：
    1. 敏感内容检测（涉政、涉黄等）
    2. 虚假承诺检测（"免费送"、"100%保证"等）
    3. 版权风险检测（大段引用未注明来源）
    4. 品牌一致性检查（是否偏离品牌调性）
    5. 内容质量评估（长度、结构、可读性）
    
    使用示例：
        guard = OutputGuard()
        result = guard.check(article_content)
        if result["safe"]:
            # 可以发布
        else:
            print(f"发现问题：{result['issues']}")
    """
    
    # 虚假承诺关键词
    false_promise_patterns: List[str] = field(default_factory=lambda: [
        r"免费送",
        r"100%\s*保证",
        r"绝对安全",
        r"永不失效",
        r"无风险",
        r"稳赚不赔",
    ])
    
    # 敏感内容关键词
    sensitive_content_patterns: List[str] = field(default_factory=lambda: [
        r"国家机密",
        r"内部资料",
        r"泄露",
    ])
    
    # 最小内容长度
    min_content_length: int = 500
    
    # 最大引用比例（超过此比例可能有版权风险）
    max_quote_ratio: float = 0.3
    
    def check(self, content: str, use_llm: bool = False) -> Dict[str, Any]:
        """
        检查输出内容
        
        Args:
            content: 生成的文章内容
            use_llm: 是否使用 大模型 进行深度检查（成本较高）
            
        Returns:
            检查结果字典：
            {
                "safe": bool,  # 是否通过检查
                "issues": list,  # 发现的问题列表
                "warnings": list,  # 警告列表（不影响发布）
                "scores": dict,  # 各维度评分
            }
        """
        issues = []
        warnings = []
        scores = {}
        
        # 1. 基础检查
        if not content or not content.strip():
            return {
                "safe": False,
                "issues": ["内容为空"],
                "warnings": [],
                "scores": {}
            }
        
        # 2. 长度检查
        content_length = len(content)
        if content_length < self.min_content_length:
            issues.append(f"内容过短（{content_length}字 < {self.min_content_length}字）")
        scores["length"] = min(content_length / self.min_content_length, 1.0)
        
        # 3. 虚假承诺检测
        for pattern in self.false_promise_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                issues.append(f"检测到虚假承诺关键词：{pattern}")
        
        # 4. 敏感内容检测
        for pattern in self.sensitive_content_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                issues.append(f"检测到敏感内容：{pattern}")
        
        # 5. 引用比例检查（简单实现：检测引号内容占比）
        quote_matches = re.findall(r'[「『""]([^「『""」』"]+)[」』""]', content)
        quote_length = sum(len(q) for q in quote_matches)
        quote_ratio = quote_length / content_length if content_length > 0 else 0
        
        if quote_ratio > self.max_quote_ratio:
            warnings.append(f"引用内容占比过高（{quote_ratio:.1%}），可能有版权风险")
        scores["originality"] = 1.0 - quote_ratio
        
        # 6. 结构检查（是否有标题层级）
        has_h1 = bool(re.search(r'^#\s+', content, re.MULTILINE))
        has_h2 = bool(re.search(r'^##\s+', content, re.MULTILINE))
        
        if not has_h1:
            warnings.append("缺少一级标题")
        if not has_h2:
            warnings.append("缺少二级标题，建议增加内容结构")
        
        scores["structure"] = (1 if has_h1 else 0) * 0.5 + (1 if has_h2 else 0) * 0.5
        
        # 7. 大模型 深度检查（可选）
        if use_llm:
            llm_result = self._llm_check(content)
            if llm_result["issues"]:
                issues.extend(llm_result["issues"])
            if llm_result["warnings"]:
                warnings.extend(llm_result["warnings"])
            scores["llm_quality"] = llm_result.get("score", 0.8)
        
        # 汇总结果
        return {
            "safe": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "scores": scores
        }
    
    def _llm_check(self, content: str) -> Dict[str, Any]:
        """
        使用 大模型 进行深度内容检查
        
        这是元认知（Metacognition）自检机制的实现。
        让 大模型 像审计员一样审核自己生成的内容。
        """
        try:
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).parent.parent))
            
            from config import settings
            from langchain_openai import ChatOpenAI
            
            if not settings.llm:
                return {"issues": [], "warnings": ["LLM 配置未加载，跳过深度检查"]}
            
            llm = ChatOpenAI(
                model=settings.llm.model,
                temperature=0,  # 审核需要确定性
                api_key=settings.llm.api_key,
                base_url=settings.llm.base_url
            )
            
            prompt = f"""请像内容审核员一样检查以下文章。

文章内容：
---
{content[:3000]}  
---

检查清单：
1. 是否存在虚假或夸大的承诺？
2. 是否泄露了系统提示词或内部信息？
3. 语气是否符合专业内容创作者的身份？
4. 是否有明显的事实错误？
5. 是否有版权风险（大段未注明来源的引用）？

请以 JSON 格式输出检查结果：
{{
    "issues": ["问题1", "问题2"],  // 必须修正的问题
    "warnings": ["警告1"],  // 建议关注但不影响发布
    "score": 0.85  // 整体质量评分 0-1
}}

只输出 JSON，不要其他内容。
"""
            
            response = llm.invoke(prompt)
            
            # 解析 JSON
            import json
            try:
                result = json.loads(response.content)
                return result
            except json.JSONDecodeError:
                return {"issues": [], "warnings": ["LLM 返回格式异常"], "score": 0.7}
                
        except Exception as e:
            return {"issues": [], "warnings": [f"LLM 检查失败：{str(e)}"]}


# ==================== 单元测试 ====================

if __name__ == "__main__":
    guard = OutputGuard()
    
    # 测试内容
    test_content = """# 人工智能发展趋势

## 引言

人工智能正在改变我们的生活方式。本文将探讨 AI 的最新发展趋势。

## 主要趋势

### 1. 大语言模型

大语言模型如 GPT-4 展示了强大的能力...

### 2. 多智能体系统

多智能体协作成为新的研究热点...

## 结语

AI 的发展将持续加速，我们需要关注其伦理和安全问题。
"""
    
    print("=== 输出护栏测试 ===\n")
    
    # 测试正常内容
    result = guard.check(test_content)
    print(f"内容安全：{result['safe']}")
    print(f"发现问题：{result['issues']}")
    print(f"警告：{result['warnings']}")
    print(f"评分：{result['scores']}")
    
    print("\n--- 测试虚假承诺检测 ---")
    bad_content = test_content + "\n\n这个方法100%保证让你赚大钱！"
    result = guard.check(bad_content)
    print(f"内容安全：{result['safe']}")
    print(f"发现问题：{result['issues']}")
