"""
==================================================================================
[并行子图] - LangGraph并行处理与子图复用示例
==================================================================================
本示例展示如何用Send动态创建并行任务。

核心概念:
1. Send - 动态创建并行任务
2. Subgraph - 定义可复用的子流程
3. operator.add - 自动合并并行结果
4. Entry Point & Finish Point - 子图的入口和出口

代码来源:改编自LangGraph官方fanout_to_subgraph.py示例
==================================================================================
"""

import operator
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.constants import END, START
from langgraph.graph.state import StateGraph
from langgraph.types import Send


# ===== 步骤1:定义主图的State =====
class OverallState(TypedDict):
    """主图的状态定义

    subjects: 主题列表,输入数据
    jokes: 生成的笑话列表,使用operator.add累积(自动合并多个结果)
    """
    subjects: list[str]
    jokes: Annotated[list[str], operator.add]


# ===== 步骤2:定义子图的State =====
class JokeInput(TypedDict):
    """子图的输入"""
    subject: str


class JokeOutput(TypedDict):
    """子图的输出"""
    jokes: list[str]


class JokeState(JokeInput, JokeOutput):
    """子图的完整状态(输入+输出)"""
    pass


# ===== 步骤3:定义子图的节点 =====
def edit(state: JokeInput) -> dict:
    """编辑主题,添加趣味性"""
    subject = state["subject"]
    print(f"[edit] 处理主题: {subject}")
    return {"subject": f"{subject} - 哈哈哈"}


def generate(state: JokeInput) -> dict:
    """生成笑话(这里简化为模板生成,实际应调用大模型)"""
    print(f"[generate] 生成关于 '{state['subject']}' 的笑话")
    return {"jokes": [f"关于{state['subject']}的笑话"]}


def enhance(state: JokeOutput) -> dict:
    """增强笑话(添加后缀)"""
    enhanced = state["jokes"][0] + " - 笑死了"
    print(f"[enhance] 增强笑话: {enhanced}")
    return {"jokes": [enhanced]}


# ===== 步骤4:构建子图 =====
subgraph = StateGraph(JokeState, input=JokeInput, output=JokeOutput)
subgraph.add_node("edit", edit)
subgraph.add_node("generate", generate)
subgraph.add_node("enhance", enhance)

# 定义子图流程:edit → generate → enhance
subgraph.set_entry_point("edit")
subgraph.add_edge("edit", "generate")
subgraph.add_edge("generate", "enhance")
subgraph.set_finish_point("enhance")  # 从enhance输出结果

# 编译子图
compiled_subgraph = subgraph.compile()


# ===== 步骤5:定义主图的分发函数 =====
def fanout_to_jokes(state: OverallState) -> list[Send]:
    """分发函数:为每个主题创建一个并行任务

    返回Send对象列表,每个Send指定:
    - 目标节点:"generate_joke"
    - 输入数据:{"subject": s}
    """
    print(f"\n[fanout] 开始为 {len(state['subjects'])} 个主题创建并行任务...")
    return [
        Send("generate_joke", {"subject": s})
        for s in state["subjects"]
    ]


# ===== 步骤6:构建主图 =====
main_graph = StateGraph(OverallState)

# 添加子图作为节点
main_graph.add_node("generate_joke", compiled_subgraph)

# 添加条件边:从START分发到子图
main_graph.add_conditional_edges(START, fanout_to_jokes)

# 子图执行完毕后流转到END
main_graph.add_edge("generate_joke", END)

# 编译主图
graph = main_graph.compile()


# ===== 步骤7:运行示例 =====
if __name__ == "__main__":
    print("=" * 80)
    print("并行子图示例:为多个主题生成笑话")
    print("=" * 80)

    # 输入:3个主题
    inputs = {"subjects": ["猫", "狗", "鸟"]}

    print(f"\n输入主题: {inputs['subjects']}")

    # 执行
    result = graph.invoke(inputs)

    print("\n" + "=" * 80)
    print("最终结果:")
    print("=" * 80)
    print(f"输入主题: {result['subjects']}")
    print(f"\n生成的笑话:")
    for i, joke in enumerate(result["jokes"], 1):
        print(f"  {i}. {joke}")
    print("=" * 80)
