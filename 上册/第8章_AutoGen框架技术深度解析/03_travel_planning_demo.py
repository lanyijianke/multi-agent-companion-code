#!/usr/bin/env python3
"""
第8章 AutoGen框架技术深度解析 - 示例3：旅行规划群聊

多智能体群聊团队
学习目标：理解AutoGen的群聊模式（多智能体 + RoundRobinGroupChat）

这个示例展示了AutoGen群聊的核心价值：
- 4个专业智能体按顺序协作
- 共享对话历史，信息完全透明
- 每个角色专注自己的专业领域
- 最终产出完整的旅行计划

智能体角色：
1. 旅行规划师 - 设计总体行程框架
2. 本地专家 - 补充地道体验建议
3. 语言顾问 - 提供沟通和文化建议
4. 汇总专家 - 整合完整方案

运行方式：
    export OPENAI_API_KEY="sk-your-key"
    python 03_travel_planning_demo.py [destination] [days]

示例：
    python 03_travel_planning_demo.py "日本" "5"

注意：群聊模式Token消耗较高，建议先用小任务测试
"""

import asyncio
import os
import sys

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import TextMentionTermination, MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


# ==================================================================================
# [环境验证]
# ==================================================================================
def check_environment():
    """检查必要的环境配置"""
    if not os.getenv("OPENAI_API_KEY"):
        print("错误：请设置 OPENAI_API_KEY 环境变量")
        print("示例：export OPENAI_API_KEY='sk-your-key'")
        sys.exit(1)


# ==================================================================================
# [智能体定义]
# ==================================================================================
def create_agents(model_client):
    """创建4个专业智能体
    
    每个智能体有明确的角色定位：
    - description：用于告诉其他智能体这个角色是做什么的
    - system_message：定义智能体的行为准则
    """
    
    # 智能体1：旅行规划师
    planner_agent = AssistantAgent(
        "travel_planner",
        model_client=model_client,
        description="专业的旅行规划专家，负责设计总体行程",
        system_message="""你是一个经验丰富的旅行规划师。
        请根据用户需求创建详细的旅行方案，包括每日行程、景点、交通、住宿等。
        注意时间安排的合理性和可行性。
        保持简洁，每日行程用列表形式呈现。"""
    )

    # 智能体2：本地专家
    local_agent = AssistantAgent(
        "local_expert",
        model_client=model_client,
        description="熟悉当地文化和特色的旅游顾问",
        system_message="""你是本地旅游专家，对目的地有深入了解。
        请基于旅行规划师的方案，补充地道的本地体验建议：
        - 隐藏宝藏景点
        - 必尝美食推荐
        - 最佳游览时间
        - 文化注意事项
        保持简洁，突出重点。"""
    )

    # 智能体3：语言顾问
    language_agent = AssistantAgent(
        "language_advisor",
        model_client=model_client,
        description="语言沟通专家，提供跨文化交流建议",
        system_message="""你是语言和跨文化沟通专家。
        请审查旅行方案，提供以下建议：
        - 语言环境说明（当地语言、英语普及度）
        - 5-10个实用短语
        - 文化差异提示
        - 应急沟通建议
        保持简洁实用。"""
    )

    # 智能体4：汇总专家
    travel_summary_agent = AssistantAgent(
        "summary_expert",
        model_client=model_client,
        description="旅行方案整合专家，负责生成最终计划",
        system_message="""你是信息整合专家。
        请将所有专家的建议整合为完整的结构化旅行计划。
        
        输出格式：
        1. 行前准备（语言、通讯、注意事项）
        2. 每日详细行程（时间、地点、活动、餐饮）
        3. 预算概览
        4. 应急信息
        
        完成后在回复末尾加上 TERMINATE 表示计划已完成。"""
    )

    return [planner_agent, local_agent, language_agent, travel_summary_agent]


# ==================================================================================
# [主函数]
# ==================================================================================
async def main():
    """旅行规划群聊示例
    
    流程：
    1. 用户提出旅行需求
    2. 4个智能体按顺序发言
    3. 汇总专家整合方案并触发终止
    """

    # 从命令行参数获取目的地和天数
    destination = sys.argv[1] if len(sys.argv) > 1 else "尼泊尔"
    days = sys.argv[2] if len(sys.argv) > 2 else "3"

    # 配置模型客户端
    model_name = os.getenv("OPENAI_MODEL", "gpt-4")
    is_openai_model = model_name.startswith("gpt-") or model_name.startswith("o1-") or model_name.startswith("o3-")
    
    if is_openai_model:
        model_client = OpenAIChatCompletionClient(model=model_name)
    else:
        model_client = OpenAIChatCompletionClient(
            model=model_name,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown"
            }
        )

    # 创建智能体
    agents = create_agents(model_client)

    # 创建终止条件
    # 组合条件：TERMINATE关键词 或 达到最大消息数
    termination = TextMentionTermination("TERMINATE") | MaxMessageTermination(max_messages=12)

    # 创建RoundRobin团队
    group_chat = RoundRobinGroupChat(
        agents,
        termination_condition=termination
    )

    # 定义任务
    task = f"规划一次{days}天的{destination}之旅。"

    print("=" * 70)
    print("AutoGen 旅行规划群聊示例")
    print("=" * 70)
    print(f"\n任务: {task}")
    print(f"智能体: {', '.join([a.name for a in agents])}")
    print("\n" + "-" * 70)

    # 运行团队并实时输出
    await Console(group_chat.run_stream(task=task))

    print("-" * 70)
    print("旅行计划生成完成！")
    print("=" * 70)

    # 关闭模型客户端
    await model_client.close()


# ==================================================================================
# [入口]
# ==================================================================================
if __name__ == "__main__":
    check_environment()
    asyncio.run(main())
