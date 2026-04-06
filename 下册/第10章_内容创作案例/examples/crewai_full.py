#!/usr/bin/env python3
"""
CrewAI 完整六角色生产级内容创作系统示例

本示例展示完整的内容创作流水线，包含：
- 5个专业 Agent（研究员、撰稿人、编辑、SEO专家、事实核查员）
- 6个任务（研究、写作、编辑审核、SEO优化、事实核查、修改优化）
- 内容护栏（输入过滤、输出自检）

这是生产级的内容创作系统示例，展示 CrewAI 框架在任务驱动场景下的最佳实践。

运行方式：
    python examples/crewai_full.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from crewai import Crew, Process
from config import settings

# 导入完整的 Agent 和 Task 定义
from agents import (
    create_researcher_agent,
    create_writer_agent,
    create_editor_agent,
    create_seo_agent,
    create_fact_checker_agent
)
from tasks import (
    create_research_task,
    create_write_task,
    create_edit_task,
    create_seo_task,
    create_fact_check_task,
    create_revise_task
)
from guardrails import InputGuard, OutputGuard


def run_full_crew(
    topic: str,
    target_audience: str = "技术开发者",
    content_type: str = "技术博客",
    word_count: int = 2000
) -> dict:
    """
    运行完整的六角色内容创作 Crew
    
    流程：
    研究员 → 撰稿人 → [编辑 | SEO专家 | 事实核查员] → 撰稿人(修改)
    
    Args:
        topic: 文章主题
        target_audience: 目标受众
        content_type: 内容类型
        word_count: 目标字数
        
    Returns:
        包含文章和元数据的字典
    """
    print("=" * 60)
    print("🚀 启动 CrewAI 完整内容创作流水线")
    print("=" * 60)
    print(f"📌 主题：{topic}")
    print(f"👥 受众：{target_audience}")
    print(f"📋 类型：{content_type}")
    print(f"📏 字数：{word_count}")
    print("=" * 60 + "\n")
    
    # ========== 输入护栏检查 ==========
    input_guard = InputGuard()
    is_safe, message = input_guard.check(topic)
    
    if not is_safe:
        print(f"🚫 输入护栏拦截：{message}")
        return {
            "status": "blocked",
            "reason": message,
            "article": None
        }
    
    print("✅ 输入护栏检查通过\n")
    
    # ========== 构建主题信息 ==========
    topic_info = {
        "topic": topic,
        "target_audience": target_audience,
        "content_type": content_type,
        "word_count": word_count,
        "key_points": [],
        "style": "专业但易懂"
    }
    
    # ========== 创建 Agents ==========
    print("🔧 初始化智能体团队...")
    
    researcher = create_researcher_agent()
    writer = create_writer_agent()
    editor = create_editor_agent()
    seo_specialist = create_seo_agent()
    fact_checker = create_fact_checker_agent()
    
    print("✅ 5个专业智能体已就绪\n")
    
    # ========== 创建 Tasks ==========
    print("📋 构建任务流程...")
    
    # 任务1：研究（无依赖）
    research_task = create_research_task(researcher, topic_info)
    
    # 任务2：写作（依赖研究）
    write_task = create_write_task(writer, topic_info, context=[research_task])
    
    # 任务3-5：并行审核（都依赖写作）
    edit_task = create_edit_task(editor, context=[write_task])
    seo_task = create_seo_task(seo_specialist, context=[write_task])
    fact_check_task = create_fact_check_task(fact_checker, context=[write_task])
    
    # 任务6：修改优化（依赖所有审核任务）
    revise_task = create_revise_task(
        writer,
        topic_info,
        context=[write_task, edit_task, seo_task, fact_check_task]
    )
    
    print("✅ 6个任务已配置\n")
    
    # ========== 组装 Crew ==========
    crew = Crew(
        agents=[researcher, writer, editor, seo_specialist, fact_checker],
        tasks=[
            research_task,
            write_task,
            edit_task,
            seo_task,
            fact_check_task,
            revise_task
        ],
        process=Process.sequential,
        verbose=True
    )
    
    # ========== 执行 ==========
    print("🔄 开始执行创作流程...\n")
    result = crew.kickoff()
    article_content = str(result)
    
    # ========== 输出护栏检查 ==========
    print("\n🔍 执行输出护栏检查...")
    output_guard = OutputGuard()
    check_result = output_guard.check(article_content)
    
    if not check_result["safe"]:
        print(f"⚠️  输出护栏发现问题：{check_result['issues']}")
        # 生产环境可触发修正流程，这里仅记录
    else:
        print("✅ 输出护栏检查通过")
    
    # ========== 返回结果 ==========
    print("\n" + "=" * 60)
    print("🎉 完整流水线执行完成！")
    print("=" * 60)
    
    return {
        "status": "completed",
        "article": article_content,
        "metadata": {
            "topic": topic,
            "target_audience": target_audience,
            "content_type": content_type,
            "word_count": word_count,
            "agents_used": [
                "Researcher",
                "Writer", 
                "Editor",
                "SEO Specialist",
                "Fact Checker"
            ],
            "output_guard_result": check_result
        }
    }


def main():
    """主函数"""
    print("""
╔═══════════════════════════════════════════════════════════╗
║         CrewAI 完整六角色生产级内容创作系统               ║
║                                                           ║
║   包含：5个Agent、6个Task、输入/输出护栏                 ║
║   展示生产级多智能体协作系统的完整实现                   ║
╚═══════════════════════════════════════════════════════════╝
""")
    
    if not settings.validate():
        print("请先配置 model_configs.json")
        return
    
    # 获取用户输入
    topic = input("请输入文章主题 [默认：多智能体协作系统的设计与实现]：").strip()
    topic = topic or "多智能体协作系统的设计与实现"
    
    audience = input("目标受众 [默认：技术开发者和AI爱好者]：").strip()
    audience = audience or "技术开发者和AI爱好者"
    
    # 运行完整流水线
    result = run_full_crew(
        topic=topic,
        target_audience=audience,
        content_type="技术博客",
        word_count=2000
    )
    
    # 输出结果
    if result["status"] == "completed":
        print("\n" + "=" * 60)
        print("📄 生成的文章：")
        print("=" * 60)
        # 只显示前2000字符
        article = result["article"]
        if len(article) > 2000:
            print(article[:2000] + "\n\n... [内容过长，已截断] ...")
        else:
            print(article)
    else:
        print(f"\n❌ 创作失败：{result.get('reason', '未知原因')}")


if __name__ == "__main__":
    main()
