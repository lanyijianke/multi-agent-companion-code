#!/usr/bin/env python3
"""
第8章 AutoGen框架技术深度解析 - 示例1：Writer-Critic双智能体协作

从双智能体对话开始
学习目标：理解AutoGen的基础对话模式（AssistantAgent + 终止条件 + RoundRobinGroupChat）

这个示例展示了AutoGen对话驱动范式的核心价值：
- Writer智能体负责内容创作
- Critic智能体负责审核和提出改进建议
- 两者通过多轮对话迭代优化，最终产出高质量内容

核心概念：
1. AssistantAgent - AutoGen的智能体抽象
2. system_message - 定义智能体的角色和行为准则
3. MaxMessageTermination - 限制最大对话轮次（安全机制）
4. TextMentionTermination - 通过关键词触发终止
5. RoundRobinGroupChat - 轮流发言的团队模式

运行方式：
    export OPENAI_API_KEY="sk-your-key"
    python 01_writer_critic_demo.py

预期输出：
    Writer和Critic多轮对话，产出经过审核的高质量文章
"""

import asyncio
import os
import sys

# 自动加载.env文件（如果存在）
try:
    from dotenv import load_dotenv
    load_dotenv()  # 从当前目录或父目录加载.env
except ImportError:
    pass  # python-dotenv未安装，跳过

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


# ==================================================================================
# [环境验证]
# ==================================================================================
def check_environment():
    """检查必要的环境配置"""
    if not os.getenv("OPENAI_API_KEY"):
        print("=" * 60)
        print("错误：请设置 OPENAI_API_KEY 环境变量")
        print("=" * 60)
        print()
        print("方法1 - 使用.env文件（推荐）:")
        print("  1. cp ../.env.example ../.env")
        print("  2. 编辑.env填入API密钥")
        print("  3. 重新运行此脚本")
        print()
        print("方法2 - 命令行导出:")
        print("  export OPENAI_API_KEY='sk-your-key'")
        print()
        print("支持的API服务：OpenAI、火山引擎、智谱等兼容OpenAI的服务")
        print("=" * 60)
        sys.exit(1)


# ==================================================================================
# [主函数] Writer-Critic协作
# ==================================================================================
async def main():
    """Writer-Critic双智能体协作示例
    
    流程：
    1. Writer根据任务创作初稿
    2. Critic审核并提出改进建议
    3. Writer根据反馈优化内容
    4. 循环往复，直到Critic满意（回复包含APPROVED）
    """

    # 配置模型客户端
    # 注意：如果使用非OpenAI模型，需要提供model_info
    model_name = os.getenv("OPENAI_MODEL", "gpt-4")
    
    # 判断是否为OpenAI官方模型
    is_openai_model = model_name.startswith("gpt-") or model_name.startswith("o1-") or model_name.startswith("o3-")
    
    if is_openai_model:
        model_client = OpenAIChatCompletionClient(model=model_name)
    else:
        # 非OpenAI模型需要提供model_info
        model_client = OpenAIChatCompletionClient(
            model=model_name,
            model_info={
                "vision": False,
                "function_calling": True,
                "json_output": True,
                "family": "unknown"
            }
        )

    # ==================================================================================
    # [智能体定义]
    # ==================================================================================
    
    # Writer智能体：负责写作
    writer = AssistantAgent(
        name="writer",
        model_client=model_client,
        system_message="""你是一位专业的内容创作者。
        你的任务是根据给定主题创作清晰、有吸引力的文章。

        写作要求:
        - 结构清晰,包含引言、主体和结论
        - 语言简洁易懂
        - 内容有深度但不冗长

        如果收到审核反馈,根据建议改进内容。
        当审核者表示满意时,回复中包含 APPROVED 表示完成。"""
    )

    # Critic智能体：负责审核
    critic = AssistantAgent(
        name="critic",
        model_client=model_client,
        system_message="""你是一位严谨的内容审核专家。
        你的任务是评估作家的输出,提供具体改进建议。

        评审标准:
        - 结构是否完整(引言、主体、结论)
        - 论述是否清晰有逻辑
        - 语言是否准确简洁
        - 内容是否切题

        如果内容需要改进,提出2-3条具体建议。
        如果内容已经很好,明确说"内容质量很好,可以发布",并回复中包含 APPROVED。"""
    )

    # ==================================================================================
    # [终止条件]
    # ==================================================================================
    # 组合两个终止条件：
    # 1. MaxMessageTermination - 防止无限循环的安全机制
    # 2. TextMentionTermination - 正常终止条件
    termination = MaxMessageTermination(max_messages=10) | TextMentionTermination("APPROVED")

    # ==================================================================================
    # [创建团队]
    # ==================================================================================
    # RoundRobinGroupChat：轮流发言模式
    # Writer先说 -> Critic审核 -> Writer改进 -> Critic再审核
    team = RoundRobinGroupChat(
        participants=[writer, critic],
        termination_condition=termination
    )

    # ==================================================================================
    # [运行任务]
    # ==================================================================================
    task = "写一篇关于'AutoGen框架核心优势'的简短文章,约200字。"

    print("=" * 70)
    print("Writer-Critic 双智能体协作示例")
    print("=" * 70)
    print(f"\n任务: {task}\n")
    print("-" * 70)

    # 运行团队并实时显示对话
    await Console(team.run_stream(task=task))

    print("-" * 70)
    print("协作完成！")
    print("=" * 70)

    # 关闭模型客户端
    await model_client.close()


# ==================================================================================
# [入口]
# ==================================================================================
if __name__ == "__main__":
    check_environment()
    asyncio.run(main())
