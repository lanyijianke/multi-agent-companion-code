#!/usr/bin/env python3
"""
第10章 CrewAI框架技术深度解析 - 示例2：Job Posting配置驱动

配置驱动的Job Posting案例
学习目标：理解CrewAI的配置驱动架构（YAML配置 + 装饰器模式）

这个示例展示了CrewAI在工程实践中的推荐用法：
1. YAML配置文件定义智能体和任务
2. @CrewBase装饰器自动加载配置
3. @agent、@task、@crew装饰器组装组件
4. 配置与代码分离，便于维护

项目结构：
    02_job_posting_demo/
    ├── config/
    │   ├── agents.yaml    # 智能体配置
    │   └── tasks.yaml     # 任务配置
    ├── crew.py            # Crew定义（本文件）
    └── main.py            # 入口文件

运行方式：
    export OPENAI_API_KEY="sk-your-key"
    python main.py

预期输出：
    三个智能体依次执行，生成完整的职位描述并保存到job_description.md
"""

import os
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from _llm import build_llm

# 共享 LLM 实例，自动从 model_configs.json 或环境变量读取配置
_SHARED_LLM = build_llm()


# ==================================================================================
# [核心类] 职位发布自动化Crew
# ==================================================================================
@CrewBase
class JobPostingCrew:
    """Job Posting Automation Crew
    
    @CrewBase装饰器提供了：
    1. 自动加载YAML配置文件
    2. 自动收集所有@agent和@task装饰的方法
    3. 依赖注入和生命周期管理
    """

    # 配置文件路径（相对于本文件所在目录）
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    # ==================================================================================
    # [智能体定义] 使用@agent装饰器
    # ==================================================================================
    
    @agent
    def job_analyst(self) -> Agent:
        """创建职位分析师智能体"""
        return Agent(
            config=self.agents_config['job_analyst'],
            llm=_SHARED_LLM,
            verbose=True,
        )

    @agent
    def content_writer(self) -> Agent:
        """创建内容撰写专家智能体"""
        return Agent(
            config=self.agents_config['content_writer'],
            llm=_SHARED_LLM,
            verbose=True,
        )

    @agent
    def compliance_reviewer(self) -> Agent:
        """创建合规审核专家智能体"""
        return Agent(
            config=self.agents_config['compliance_reviewer'],
            llm=_SHARED_LLM,
            verbose=True,
        )

    # ==================================================================================
    # [任务定义] 使用@task装饰器
    # ==================================================================================
    
    @task
    def analyze_job_requirements(self) -> Task:
        """创建职位分析任务"""
        return Task(
            config=self.tasks_config['analyze_job_requirements'],
        )

    @task
    def write_job_description(self) -> Task:
        """创建职位描述撰写任务"""
        return Task(
            config=self.tasks_config['write_job_description'],
        )

    @task
    def review_for_compliance(self) -> Task:
        """创建合规审核任务"""
        return Task(
            config=self.tasks_config['review_for_compliance'],
            output_file='job_description.md'  # 最终输出保存到文件
        )

    # ==================================================================================
    # [Crew组装] 使用@crew装饰器
    # ==================================================================================
    
    @crew
    def crew(self) -> Crew:
        """组装完整的Crew
        
        self.agents和self.tasks会自动收集所有装饰器标记的对象
        """
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,  # 顺序执行
            verbose=True,
        )
