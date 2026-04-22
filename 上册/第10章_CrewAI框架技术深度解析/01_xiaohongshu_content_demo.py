#!/usr/bin/env python3
"""
第10章 CrewAI框架技术深度解析 - 示例1：小红书内容创作

从最简单的Crew开始
学习目标：理解CrewAI的核心抽象（Agent、Task、Crew、Process）

这个示例用纯Python代码（不到50行）定义了一个三智能体协作系统：
- 内容策略师：分析主题，确定内容方向
- 创意撰写者：创作小红书风格文案
- 视觉顾问：建议配图风格

核心概念：
1. Agent - 由role、goal、backstory定义的智能体
2. Task - 由description和expected_output定义的任务
3. Crew - 将智能体和任务组装成协作单元
4. Process.sequential - 按顺序执行任务

运行方式：
    export OPENAI_API_KEY="sk-your-key"
    python 01_xiaohongshu_content_demo.py

预期输出：
    三个智能体依次执行，产出完整的小红书内容方案
"""

import json
import os
import sys
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from crewai import Agent, Task, Crew, Process, LLM


# ==================================================================================
# [模型配置]
# ==================================================================================
def create_llm(temperature: float = 0.7):
    """创建 CrewAI LLM 客户端。

    优先级：
    1. 项目根目录 model_configs.json 中 MODEL_PROVIDER 指定的 provider（默认 volc_engine）
    2. 环境变量 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
    """
    config_path = None
    for parent in [Path(__file__).resolve().parent, *Path(__file__).resolve().parents]:
        candidate = parent / "model_configs.json"
        if candidate.exists():
            config_path = candidate
            break

    provider = os.getenv("MODEL_PROVIDER", "volc_engine")

    if config_path is not None:
        cfg = json.loads(config_path.read_text(encoding="utf-8")).get(provider, {})
        if cfg.get("api_key"):
            return LLM(
                model=f"openai/{cfg['model']}",
                base_url=cfg.get("base_url"),
                api_key=cfg["api_key"],
                temperature=temperature,
            )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("错误：未找到模型配置。请在项目根目录配置 model_configs.json，或设置环境变量 OPENAI_API_KEY。")
        sys.exit(1)

    model_name = os.getenv("OPENAI_MODEL", "gpt-4")
    kwargs = {"model": model_name, "api_key": api_key, "temperature": temperature}
    if os.getenv("OPENAI_BASE_URL"):
        kwargs["base_url"] = os.getenv("OPENAI_BASE_URL")
    return LLM(**kwargs)


# ==================================================================================
# [智能体定义]
# ==================================================================================
def create_agents(llm):
    """创建三个专业智能体
    
    每个智能体由role、goal、backstory三个核心属性定义：
    - role: 专业身份，影响输出风格
    - goal: 行动目标，说明要做什么
    - backstory: 背景故事，提供丰富上下文
    """
    
    # 智能体1：内容策略师
    strategist = Agent(
        role='小红书内容策略师',
        goal='分析主题并为小红书笔记制定内容策略',
        backstory="""你是一位经验丰富的社交媒体策略师，深入了解小红书用户行为。
        你擅长识别目标人群，并策划能引起共鸣的内容角度。你知道如何让内容在小红书
        的信息流中脱颖而出。""",
        llm=llm,
        verbose=True
    )
    
    # 智能体2：创意撰写者
    writer = Agent(
        role='小红书创意文案',
        goal='创作吸引人且真实的小红书笔记文案',
        backstory="""你是一位创意文案专家，善于将专业内容转化为小红书风格的轻松文案。
        你的文案既有专业深度，又保持亲和力，总能获得高互动率。你熟悉小红书的emoji
        使用习惯和标题技巧。""",
        llm=llm,
        verbose=True
    )
    
    # 智能体3：视觉顾问
    visual = Agent(
        role='视觉内容顾问',
        goal='为笔记建议视觉元素',
        backstory="""你是视觉内容专家，了解小红书用户的审美偏好。你能提供清晰、
        可执行的视觉指导，帮助设计师创作符合小红书风格的配图。""",
        llm=llm,
        verbose=True
    )
    
    return strategist, writer, visual


# ==================================================================================
# [任务定义]
# ==================================================================================
def create_tasks(strategist, writer, visual, topic: str):
    """创建三个顺序任务
    
    每个任务由description和expected_output定义：
    - description: 详细的任务说明
    - expected_output: 预期交付物
    - agent: 负责执行的智能体
    """
    
    # 任务1：内容策略分析
    task1 = Task(
        description=f'分析主题"{topic}"，并为小红书笔记制定内容策略',
        expected_output='包含目标受众、核心信息和内容角度的策略方案',
        agent=strategist
    )
    
    # 任务2：文案创作
    task2 = Task(
        description=f'基于策略方案，撰写关于{topic}的小红书笔记文案',
        expected_output='包含标题、正文和话题标签的完整文案',
        agent=writer
    )
    
    # 任务3：视觉建议
    task3 = Task(
        description='为文案建议配套的视觉元素',
        expected_output='包含图片风格、色调和元素的详细视觉指导',
        agent=visual
    )
    
    return [task1, task2, task3]


# ==================================================================================
# [Crew组装与执行]
# ==================================================================================
def run_content_creation(topic: str):
    """运行内容创作流程
    
    Crew是CrewAI的核心组装器，它：
    - 接收智能体列表和任务列表
    - 通过process参数指定执行模式
    - 自动处理智能体间的上下文传递
    """
    print("=" * 70)
    print(f"小红书内容创作 - 主题：{topic}")
    print("=" * 70)
    
    # 创建大模型
    llm = create_llm()
    
    # 创建智能体
    strategist, writer, visual = create_agents(llm)
    
    # 创建任务
    tasks = create_tasks(strategist, writer, visual, topic)
    
    # 组装Crew
    crew = Crew(
        agents=[strategist, writer, visual],
        tasks=tasks,
        process=Process.sequential,  # 按顺序执行：策略→文案→视觉
        verbose=True
    )
    
    # 启动执行
    print("\n开始执行Crew任务...\n")
    result = crew.kickoff()
    
    print("\n" + "=" * 70)
    print("最终结果：")
    print("=" * 70)
    print(result)
    
    return result


# ==================================================================================
# [主函数]
# ==================================================================================
def main():
    """主入口"""
    # 默认主题，可通过命令行参数修改
    topic = sys.argv[1] if len(sys.argv) > 1 else "人工智能"

    run_content_creation(topic)


if __name__ == "__main__":
    main()
