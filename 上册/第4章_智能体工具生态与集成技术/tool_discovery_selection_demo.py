"""
工具发现、选择与ReAct推理演示

本演示包含两部分核心实现：
1. 工具发现与选择机制：Tool定义、分层发现、关键词发现、上下文感知选择、向量发现
2. ReAct模式的工具选择：让大模型在推理过程中自主决定工具的选择和执行顺序

作者：多智能体开发实战书籍
"""

import os
import sys
from typing import Dict, List, Any, Optional
from collections import defaultdict, Counter
import json
import re
import math
from pathlib import Path


# 允许从章节目录直接运行脚本时也能导入 companion_code 下的共享模块
_COMPANION_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(_COMPANION_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_COMPANION_CODE_ROOT))

_DEFAULT_MODEL_CONFIG = _COMPANION_CODE_ROOT / "model_configs.json"
if "MODEL_CONFIG_FILE" not in os.environ and _DEFAULT_MODEL_CONFIG.exists():
    os.environ["MODEL_CONFIG_FILE"] = str(_DEFAULT_MODEL_CONFIG)

from model_tools.model_client import get_client, call_model
from model_tools.real_tools import get_weather


# ============================================================================
# 第一部分：工具定义与发现机制
# ============================================================================

class Tool:
    """
    工具定义类

    封装了工具的完整元信息，包括名称、描述、分类、标签、参数等。
    支持序列化/反序列化、查询匹配等操作。
    """

    def __init__(self, name: str, description: str, category: str = "",
                 tags: List[str] = None, parameters: Dict[str, Any] = None,
                 usage_examples: List[str] = None, usage_context: List[str] = None):
        self.name = name
        self.description = description
        self.category = category
        self.tags = tags or []
        self.parameters = parameters or {}
        self.usage_examples = usage_examples or []
        self.usage_context = usage_context or []
        self.complexity: Optional[str] = None        # low/medium/high
        self.relevance_score: float = 0.0
        self.embedding: Optional[List[float]] = None  # 向量表示

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典"""
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "tags": self.tags,
            "parameters": self.parameters,
            "usage_examples": self.usage_examples,
            "usage_context": self.usage_context,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Tool":
        """从字典反序列化"""
        return cls(
            name=data["name"],
            description=data["description"],
            category=data.get("category", ""),
            tags=data.get("tags", []),
            parameters=data.get("parameters", {}),
            usage_examples=data.get("usage_examples", []),
            usage_context=data.get("usage_context", []),
        )

    def matches_query(self, query: str) -> bool:
        """
        判断工具是否匹配查询

        使用字符级 bigram 相似度 + 关键词包含匹配，
        适配中文无空格分隔的特点。
        """
        query_lower = query.lower()
        # 检查名称、描述、标签中是否包含查询文本的片段
        searchable = (self.name + " " + self.description + " " +
                      " ".join(self.tags)).lower()
        # 直接子串匹配
        if query_lower in searchable:
            return True
        # 将查询按2字窗口切分，检查至少一半的片段出现在searchable中
        def char_ngrams(text, n=2):
            return [text[i:i+n] for i in range(max(len(text) - n + 1, 0))]

        q_grams = char_ngrams(query_lower)
        if not q_grams:
            return False
        hits = sum(1 for g in q_grams if g in searchable)
        return hits / len(q_grams) > 0.3


class HierarchicalToolDiscovery:
    """
    分层工具发现器

    按类别、标签、关键词等多个维度建立索引，
    实现从粗到细的分层搜索。
    """

    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self.categories: Dict[str, List[str]] = defaultdict(list)
        self.tag_index: Dict[str, List[str]] = defaultdict(list)

    def add_tool(self, tool: Tool):
        """注册工具并建立索引"""
        self.tools[tool.name] = tool
        if tool.category:
            if tool.name not in self.categories[tool.category]:
                self.categories[tool.category].append(tool.name)
        for tag in tool.tags:
            if tool.name not in self.tag_index[tag]:
                self.tag_index[tag].append(tool.name)

    def discover_by_category(self, category: str) -> List[Tool]:
        """按类别发现工具"""
        names = self.categories.get(category, [])
        return [self.tools[n] for n in names if n in self.tools]

    def discover_by_tags(self, tags: List[str]) -> List[Tool]:
        """按标签发现工具"""
        matched_names = set()
        for tag in tags:
            for name in self.tag_index.get(tag, []):
                matched_names.add(name)
        return [self.tools[n] for n in matched_names if n in self.tools]

    def discover_by_complexity(self, complexity: str) -> List[Tool]:
        """按复杂度发现工具"""
        return [t for t in self.tools.values() if t.complexity == complexity]

    def hierarchical_search(self, query: str) -> Dict[str, List[Tool]]:
        """
        分层搜索：精确匹配 → 类别匹配 → 标签匹配 → 模糊匹配

        从最精确到最宽泛逐层搜索，每层返回不同置信度的结果。
        """
        result = {
            "exact_matches": [],
            "category_matches": [],
            "tag_matches": [],
            "related_matches": [],
        }
        query_lower = query.lower()

        for tool in self.tools.values():
            # 精确匹配：名称或描述包含查询
            if query_lower in tool.name.lower() or query_lower in tool.description.lower():
                result["exact_matches"].append(tool)
            # 类别匹配
            elif query_lower in tool.category.lower():
                result["category_matches"].append(tool)
            # 标签匹配
            elif any(query_lower in tag.lower() for tag in tool.tags):
                result["tag_matches"].append(tool)
            # 模糊匹配
            elif tool.matches_query(query):
                result["related_matches"].append(tool)

        return result

    def get_category_hierarchy(self) -> Dict[str, List[str]]:
        """获取类别层级结构"""
        return dict(self.categories)

    def get_tool_stats(self) -> Dict[str, Any]:
        """获取工具统计信息"""
        return {
            "total_tools": len(self.tools),
            "categories": {cat: len(names) for cat, names in self.categories.items()},
            "total_tags": len(self.tag_index),
        }


class KeywordBasedToolDiscovery:
    """
    关键词工具发现器

    为每个工具构建字符级关键词索引，支持中文文本的模糊搜索。
    使用关键词命中次数进行轻量排序，适合演示和小规模工具集。
    """

    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self.keyword_index: Dict[str, List[str]] = defaultdict(list)

    def add_tool(self, tool: Tool):
        """注册工具并建立关键词索引"""
        self.tools[tool.name] = tool
        # 提取中文/英文关键词（2字或以上的片段）
        text = tool.name + " " + tool.description + " " + " ".join(tool.tags)
        keywords = self._extract_keywords(text)
        for kw in keywords:
            if tool.name not in self.keyword_index[kw]:
                self.keyword_index[kw].append(tool.name)

    def _extract_keywords(self, text: str) -> List[str]:
        """
        提取关键词：中文按2-4字窗口滑动，英文按单词

        这种方式无需外部分词器，适合演示和轻量场景。
        """
        keywords = set()
        # 英文单词
        for word in re.findall(r'[a-zA-Z_]+', text):
            if len(word) >= 2:
                keywords.add(word.lower())
        # 中文字符段落的 n-gram
        chinese_parts = re.findall(r'[\u4e00-\u9fff]+', text)
        for part in chinese_parts:
            for n in range(2, min(5, len(part) + 1)):
                for i in range(len(part) - n + 1):
                    keywords.add(part[i:i+n])
        return list(keywords)

    def search_by_keywords(self, query: str) -> List[Tool]:
        """按关键词搜索工具，按匹配度排序"""
        query_keywords = self._extract_keywords(query)
        scores: Dict[str, int] = Counter()
        for kw in query_keywords:
            for tool_name in self.keyword_index.get(kw, []):
                scores[tool_name] += 1
        # 按得分排序
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [self.tools[name] for name, _ in ranked if name in self.tools]

    def get_popular_keywords(self, top_n: int = 10) -> List[str]:
        """获取热门关键词（覆盖工具最多的关键词）"""
        kw_counts = [(kw, len(names)) for kw, names in self.keyword_index.items()]
        kw_counts.sort(key=lambda x: x[1], reverse=True)
        return [kw for kw, _ in kw_counts[:top_n]]


class ContextAwareToolSelector:
    """
    上下文感知工具选择器

    根据用户输入的意图、实体、关键词等上下文信息，
    结合工具的使用场景进行智能选择，并单独提供基于历史的推荐接口。
    """

    def __init__(self, client=None):
        self.tools: Dict[str, Tool] = {}
        self.context_patterns: Dict[str, List[str]] = {
            "query": ["查询", "搜索", "找", "获取", "查看"],
            "analyze": ["分析", "评估", "统计", "检查"],
            "create": ["创建", "生成", "写", "制作"],
            "modify": ["修改", "更新", "编辑", "调整"],
            "calculate": ["计算", "算", "求", "统计"],
        }
        self.tool_history: Dict[str, Dict[str, int]] = {}  # user_id -> {tool_name: count}
        self.client = client

    def add_tool(self, tool: Tool):
        """注册工具"""
        self.tools[tool.name] = tool

    def analyze_context(self, user_input: str) -> Dict[str, Any]:
        """
        分析用户输入的上下文

        如果有大模型客户端则使用智能分析，否则使用规则匹配。
        """
        if self.client:
            return self._llm_analyze_context(user_input)
        return self._rule_analyze_context(user_input)

    def _rule_analyze_context(self, user_input: str) -> Dict[str, Any]:
        """基于规则的上下文分析"""
        intent = "unknown"
        for intent_name, patterns in self.context_patterns.items():
            if any(p in user_input for p in patterns):
                intent = intent_name
                break
        # 提取关键词（简单的中文 bigram）
        keywords = [user_input[i:i+2] for i in range(max(len(user_input) - 1, 0))]
        return {
            "intent": intent,
            "entities": [],
            "keywords": keywords[:5],
        }

    def _llm_analyze_context(self, user_input: str) -> Dict[str, Any]:
        """使用大模型分析上下文"""
        prompt = f"""分析以下用户输入的意图、关键词和实体，返回JSON格式：
{{"intent": "意图类型", "keywords": ["关键词列表"], "entities": ["实体列表"], "confidence": 0.0-1.0}}

用户输入：{user_input}"""
        response = self.client.call_model(prompt=prompt, temperature=0.1)
        try:
            return json.loads(response.strip())
        except json.JSONDecodeError:
            # 尝试提取JSON部分
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                return json.loads(match.group())
            return self._rule_analyze_context(user_input)

    def intelligent_context_analysis(self, user_input: str) -> Dict[str, Any]:
        """智能上下文分析（使用模块级 call_model 函数）"""
        prompt = f"""分析以下用户输入的意图、关键词和实体，返回JSON格式：
{{"intent": "意图类型", "keywords": ["关键词列表"], "entities": ["实体列表"], "confidence": 0.0-1.0}}

用户输入：{user_input}"""
        try:
            response = call_model(prompt=prompt, temperature=0.1)
            result = json.loads(response.strip())
            return result
        except Exception:
            return self._rule_analyze_context(user_input)

    def select_tools_by_context(self, context: Dict[str, Any],
                                 max_tools: int = 3) -> List[Tool]:
        """根据上下文选择最合适的工具"""
        return self.rank_tools_by_context_fit(context)[:max_tools]

    def rank_tools_by_context_fit(self, context: Dict[str, Any]) -> List[Tool]:
        """
        按上下文匹配度对工具排序

        使用意图→标签/场景的字符重叠来打分。
        """
        keywords = context.get("keywords", [])
        intent = context.get("intent", "")
        scored = []
        for tool in self.tools.values():
            score = 0
            searchable = (tool.description + " " + " ".join(tool.tags) +
                          " " + " ".join(tool.usage_context)).lower()
            # 关键词命中
            for kw in keywords:
                if kw.lower() in searchable:
                    score += 2
            # 意图匹配
            if intent in searchable or intent in tool.category.lower():
                score += 3
            scored.append((tool, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, s in scored if s > 0]

    def record_tool_usage(self, user_id: str, tool_name: str):
        """记录工具使用历史"""
        if user_id not in self.tool_history:
            self.tool_history[user_id] = {}
        self.tool_history[user_id][tool_name] = (
            self.tool_history[user_id].get(tool_name, 0) + 1
        )

    def personalize_recommendations(self, user_id: str) -> List[Tool]:
        """基于使用历史的个性化推荐"""
        usage = self.tool_history.get(user_id, {})
        ranked = sorted(usage.items(), key=lambda x: x[1], reverse=True)
        return [self.tools[name] for name, _ in ranked if name in self.tools]


class VectorBasedToolDiscovery:
    """
    向量工具发现器

    使用嵌入向量进行工具的语义发现。
    通过余弦相似度将用户查询与工具描述进行语义匹配，
    比关键词匹配更能理解同义词和近义表达。
    """

    def __init__(self, client=None):
        self.tools: List[Tool] = []
        self.client = client

    def register_tool(self, tool: Tool):
        """注册工具并计算嵌入向量"""
        text = f"{tool.name}: {tool.description}"
        if self.client and hasattr(self.client, 'get_embeddings'):
            tool.embedding = self.client.get_embeddings(text)
        self.tools.append(tool)

    def discover_by_semantics(self, query: str, top_k: int = 5) -> List[tuple]:
        """
        语义发现：通过余弦相似度匹配工具

        返回 [(tool, score), ...] 按相似度降序排列
        """
        if self.client and hasattr(self.client, 'get_embeddings'):
            query_embedding = self.client.get_embeddings(query)
        else:
            return [(t, 0.0) for t in self.tools[:top_k]]

        scored = []
        for tool in self.tools:
            if tool.embedding:
                score = self._cosine_similarity(query_embedding, tool.embedding)
                scored.append((tool, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        """计算余弦相似度"""
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a ** 2 for a in vec_a)) or 1e-10
        norm_b = math.sqrt(sum(b ** 2 for b in vec_b)) or 1e-10
        return dot / (norm_a * norm_b)


# ============================================================================
# 第二部分：ReAct 模式的工具选择器
# ============================================================================


class ToolSelector:
    """
    工具选择器

    使用标准 API 工具调用（Tool Calling）实现推理循环，
    让大模型在推理过程中自主决定工具的选择和执行顺序。
    """

    def __init__(self, client=None):
        """初始化工具选择器"""
        self.client = client or get_client()  # 大模型客户端，默认 provider 由全局配置决定

    @staticmethod
    def _build_tool_schema(tool: Any) -> Dict[str, Any]:
        """将工具定义转为 OpenAI JSON Schema 格式"""
        properties = {}
        required = []
        if hasattr(tool, 'parameters') and tool.parameters:
            for param_name, param_info in tool.parameters.items():
                properties[param_name] = {
                    "type": param_info.get('type', 'string'),
                    "description": param_info.get('description', '')
                }
                if param_info.get('required', False):
                    required.append(param_name)
        schema = {
            "type": "object",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": schema,
            }
        }

    def react_select_tools(
        self,
        user_input: str,
        available_tools: List[Any],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        工具调用循环

        使用标准 API 工具调用实现多轮推理：
        模型决定调用工具 → 代码执行工具 → 结果返回模型 → 模型继续推理
        """
        tools = [self._build_tool_schema(t) for t in available_tools]

        conversation = [
            {"role": "user", "content": user_input}
        ]

        max_iterations = 5
        all_tool_calls = []
        trace = []

        for i in range(max_iterations):
            try:
                response = self.client.call_model(
                    prompt="",
                    system_prompt=system_prompt,
                    conversation_history=conversation,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.1
                )

                # 检查模型是否要调用工具
                if isinstance(response, dict) and "tool_calls" in response:
                    tool_calls = response["tool_calls"]
                    round_trace = {
                        "round": i + 1,
                        "tool_calls": tool_calls,
                        "observations": []
                    }

                    # 将 assistant 消息（含 tool_calls）加入对话历史
                    conversation.append({
                        "role": "assistant",
                        "content": response.get("content"),
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": tc["type"],
                                "function": {
                                    "name": tc["function"]["name"],
                                    "arguments": tc["function"]["arguments"]
                                }
                            }
                            for tc in tool_calls
                        ]
                    })

                    # 执行每个工具，将结果加入对话历史
                    for tc in tool_calls:
                        tool_name = tc["function"]["name"]
                        try:
                            args = json.loads(tc["function"]["arguments"])
                        except json.JSONDecodeError:
                            args = {}

                        all_tool_calls.append({"name": tool_name, "args": args})
                        result = self._execute_tool_by_name(tool_name, args)

                        print(f"  [第{i+1}轮] Action: {tool_name}({args})")
                        print(f"  [第{i+1}轮] Observation: {result}")
                        print()

                        round_trace["observations"].append(result)

                        conversation.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": str(result)
                        })

                    trace.append(round_trace)
                else:
                    # 模型返回了最终文本答案
                    final_answer = response if isinstance(response, str) else response.get("content", str(response))

                    print(f"  Final Answer: {final_answer}")
                    print()

                    trace.append({
                        "round": i + 1,
                        "final_answer": final_answer
                    })

                    return {
                        "final_answer": final_answer,
                        "iterations": i + 1,
                        "tool_calls": all_tool_calls,
                        "trace": trace
                    }

            except Exception as e:
                return {
                    "error": f"工具调用失败: {str(e)}",
                    "iterations": i + 1,
                    "tool_calls": all_tool_calls
                }

        return {
            "error": "达到最大推理次数",
            "iterations": max_iterations,
            "tool_calls": all_tool_calls
        }

    def _execute_tool_by_name(self, tool_name: str, args: Dict) -> Any:
        """根据工具名称执行工具 - 使用真实 API 或大模型生成结果"""
        if tool_name == "get_weather":
            # 调用 Open-Meteo 免费 API 获取真实天气数据
            city = args.get("city", "北京")
            try:
                result = get_weather(city)
                return (f"{result['city']}：{result['condition']}，"
                        f"温度 {result['temperature']}，"
                        f"风速 {result['wind_speed']}")
            except ValueError as e:
                return f"天气查询失败: {e}"
        elif tool_name == "calculate":
            expression = args.get("expression", "")
            try:
                # 仅允许数字和基本运算符，拒绝任意代码执行
                if not re.match(r'^[\d\s\+\-\*\/\.\(\)]+$', expression):
                    return f"不支持的表达式: {expression}"
                result = eval(expression, {"__builtins__": {}})
                return f"计算结果: {result}"
            except Exception:
                return f"计算表达式无效: {expression}"
        return f"未知工具: {tool_name}"

    def select_tools(
        self,
        user_input: str,
        available_tools: List[Any],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        工具选择主入口

        使用标准 API 工具调用，让大模型在推理过程中自主决定工具选择和执行顺序。
        """
        result = self.react_select_tools(
            user_input,
            available_tools,
            system_prompt=system_prompt,
        )
        result["explanation"] = "基于标准API工具调用的动态工具选择"
        return result


# 演示用的工具定义
class MockTool:
    """模拟工具类，用于演示"""

    def __init__(self, name: str, description: str, parameters: Dict[str, Any] = None):
        self.name = name
        self.description = description
        self.parameters = parameters or {}


CALCULATE_DEMO_SYSTEM_PROMPT = (
    "你正在演示标准 API 工具调用。"
    "遇到明确的算术计算请求时，不要直接口算，请优先调用 calculate 工具，"
    "再基于工具返回结果组织最终回答。"
)


def get_demo_cases() -> List[Dict[str, Optional[str]]]:
    """返回演示问题及其可选的示例级提示"""
    return [
        {
            "question": "今天北京天气怎么样？",
            "system_prompt": None,
        },
        {
            "question": "帮我计算一下15加27等于多少",
            "system_prompt": CALCULATE_DEMO_SYSTEM_PROMPT,
        },
    ]


def get_demo_tools() -> List["MockTool"]:
    """返回用于第4章演示的真实工具列表"""
    return [
        MockTool(
            name="get_weather",
            description="获取指定城市的天气信息",
            parameters={
                "city": {
                    "type": "string",
                    "description": "要查询天气的城市名称"
                }
            }
        ),
        MockTool(
            name="calculate",
            description="执行数学计算。遇到四则运算或明确算术请求时，应优先调用该工具，不要直接心算。",
            parameters={
                "expression": {
                    "type": "string",
                    "description": "数学表达式"
                }
            }
        )
    ]


def demo_react_tool_selection():
    """
    ReAct工具选择演示

    展示如何使用ReAct模式让智能体自主选择和调用工具
    """
    print("🤖 标准API工具调用演示")
    print("=" * 60)
    print("⚠️  注意：此演示需要有效的API密钥才能正常运行")
    print("    如果遇到网络或认证问题，请检查model_configs.json配置")
    print()

    # 创建工具选择器
    try:
        selector = ToolSelector()
        print("✅ 工具选择器初始化成功")
    except Exception as e:
        print(f"❌ 工具选择器初始化失败: {e}")
        return

    available_tools = get_demo_tools()

    demo_cases = get_demo_cases()

    for i, case in enumerate(demo_cases, 1):
        question = case["question"]
        system_prompt = case["system_prompt"]
        print(f"\n📝 测试问题 {i}: {question}")
        print("-" * 40)

        try:
            print("🤖 正在调用工具...")
            # 使用ReAct模式选择工具
            result = selector.select_tools(
                question,
                available_tools,
                system_prompt=system_prompt,
            )

            if "error" in result:
                print(f"  错误: {result['error']}")
            else:
                print(f"  推理轮数: {result.get('iterations', 0)}")
                print(f"  工具调用次数: {len(result.get('tool_calls', []))}")

        except Exception as e:
            print(f"❌ 发生异常: {e}")
            import traceback
            print(f"详细错误: {traceback.format_exc()}")

        print()


if __name__ == "__main__":
    demo_react_tool_selection()
