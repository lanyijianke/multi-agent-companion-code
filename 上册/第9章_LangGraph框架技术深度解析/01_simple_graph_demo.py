#!/usr/bin/env python3
"""
第9章 LangGraph框架技术深度解析 - 示例1：简单图结构

从最简单的图开始
学习目标：理解LangGraph的基本概念（State、Node、Edge）

这个示例只有25行代码，却包含了LangGraph的所有核心概念：
- State：定义在图中流动的数据结构
- Node：处理的基本单元，接收状态、返回更新
- Edge：定义节点之间的连接关系
- Compile：编译图结构
- Invoke：执行图

运行方式：
    python 01_simple_graph_demo.py

预期输出：
    {'text': 'ab'}
"""

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START


# ==================================================================================
# [State定义] 在图中流动的数据结构
# ==================================================================================
class State(TypedDict):
    """状态定义：图中流动的数据结构
    
    State是一个TypedDict，定义了在图中传递的数据字段。
    在这个例子中只有一个text字段，实际应用中可以包含
    对话历史、用户信息、处理进度等任何需要的数据。
    """
    text: str


# ==================================================================================
# [Node定义] 处理的基本单元
# ==================================================================================
def node_a(state: State) -> dict:
    """节点A：在文本末尾添加'a'
    
    节点是一个Python函数，接收当前状态，返回状态的部分更新（不是完整状态）。
    LangGraph会自动将返回值与当前状态合并。
    """
    print(f"node_a收到: '{state['text']}' -> 添加'a'")
    return {"text": state["text"] + "a"}


def node_b(state: State) -> dict:
    """节点B：在文本末尾添加'b'"""
    print(f"node_b收到: '{state['text']}' -> 添加'b'")
    return {"text": state["text"] + "b"}


# ==================================================================================
# [构建图结构]
# ==================================================================================
def build_graph():
    """构建并编译图结构
    
    流程：START -> node_a -> node_b -> END
    """
    # 创建状态图，传入状态类型
    graph = StateGraph(State)
    
    # 添加节点
    graph.add_node("node_a", node_a)
    graph.add_node("node_b", node_b)
    
    # 添加边：定义流转路径
    # START是LangGraph的特殊标记，表示图的入口
    graph.add_edge(START, "node_a")
    graph.add_edge("node_a", "node_b")
    
    # 编译图并返回可执行对象
    return graph.compile()


# ==================================================================================
# [主函数]
# ==================================================================================
def main():
    """运行示例"""
    print("=" * 60)
    print("LangGraph 简单图结构示例")
    print("流程：START -> node_a -> node_b -> END")
    print("=" * 60)
    
    # 构建并编译图
    compiled_graph = build_graph()
    
    # 执行图，传入初始状态
    print("\n开始执行...")
    result = compiled_graph.invoke({"text": ""})
    
    print("\n" + "=" * 60)
    print(f"最终结果: {result}")
    print("=" * 60)
    
    # 验证结果
    assert result == {"text": "ab"}, f"结果验证失败: {result}"
    print("✓ 结果验证通过")


if __name__ == "__main__":
    main()
