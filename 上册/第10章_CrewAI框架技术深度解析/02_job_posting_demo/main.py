#!/usr/bin/env python3
"""
第10章 CrewAI框架技术深度解析 - Job Posting主入口

主入口
学习目标：理解CrewAI项目的运行方式

运行方式：
    export OPENAI_API_KEY="sk-your-key"
    python main.py [job_title] [company_name]

示例：
    python main.py "Senior Python Developer" "TechCorp Labs"
"""

import os
import sys

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(__file__))

from crew import JobPostingCrew


def check_environment():
    """检查必要的环境配置"""
    if not os.getenv("OPENAI_API_KEY"):
        print("错误：请设置 OPENAI_API_KEY 环境变量")
        print("示例：export OPENAI_API_KEY='sk-your-key'")
        sys.exit(1)


def run():
    """运行职位发布Crew"""
    
    # 从命令行参数或使用默认值
    job_title = sys.argv[1] if len(sys.argv) > 1 else 'Senior Python Developer'
    company_name = sys.argv[2] if len(sys.argv) > 2 else 'TechCorp Innovation Labs'
    
    # 定义输入参数（会替换YAML中的占位符）
    inputs = {
        'job_title': job_title,
        'company_name': company_name
    }
    
    print("=" * 70)
    print(f"Job Posting Crew - 职位发布自动化")
    print(f"职位：{job_title}")
    print(f"公司：{company_name}")
    print("=" * 70)
    
    # 创建并运行Crew
    result = JobPostingCrew().crew().kickoff(inputs=inputs)
    
    print("\n" + "=" * 70)
    print("执行完成！")
    print("职位描述已保存到：job_description.md")
    print("=" * 70)
    
    return result


if __name__ == "__main__":
    check_environment()
    run()
