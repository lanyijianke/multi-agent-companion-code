"""
内容创作 Crew 定义

将所有智能体和任务组织成一个协作团队
"""
import time
from typing import Dict, Any, Optional
from crewai import Crew, Process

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
from config import settings
from utils import get_global_metrics, get_global_tracker


class ContentCreationCrew:
    """
    内容创作 Crew
    
    将5个专业智能体组织成协作团队：
    1. 研究员 - 收集资料
    2. 撰稿人 - 创作内容
    3. 编辑 - 审核质量
    4. SEO专家 - 优化搜索
    5. 事实核查员 - 验证事实
    """
    
    def __init__(self, verbose: bool = True):
        """
        初始化 Crew
        
        Args:
            verbose: 是否显示详细日志
        """
        self.verbose = verbose
        self.metrics = get_global_metrics()
        self.cost_tracker = get_global_tracker()
        
        # 创建智能体（延迟初始化）
        self._agents_initialized = False
        self.researcher = None
        self.writer = None
        self.editor = None
        self.seo_specialist = None
        self.fact_checker = None
    
    def _init_agents(self):
        """延迟初始化智能体"""
        if self._agents_initialized:
            return
        
        print("🚀 正在初始化智能体团队...")
        
        self.researcher = create_researcher_agent()
        self.writer = create_writer_agent()
        self.editor = create_editor_agent()
        self.seo_specialist = create_seo_agent()
        self.fact_checker = create_fact_checker_agent()
        
        self._agents_initialized = True
        print("✅ 智能体团队初始化完成\n")
    
    def create_content(
        self,
        topic: str,
        target_audience: str = "技术开发者和AI爱好者",
        content_type: str = "技术博客",
        word_count: int = 2000,
        key_points: Optional[list] = None,
        style: str = "专业但易懂"
    ) -> Dict[str, Any]:
        """
        创建内容
        
        Args:
            topic: 文章主题
            target_audience: 目标受众
            content_type: 内容类型
            word_count: 目标字数
            key_points: 关键要点列表
            style: 写作风格
            
        Returns:
            创作结果，包含文章和元数据
        """
        # 初始化智能体
        self._init_agents()
        
        # 构建主题信息
        topic_info = {
            "topic": topic,
            "target_audience": target_audience,
            "content_type": content_type,
            "word_count": word_count,
            "key_points": key_points or [],
            "style": style
        }
        
        print("=" * 60)
        print(f"📝 开始创作：{topic}")
        print("=" * 60)
        print(f"📌 目标受众：{target_audience}")
        print(f"📌 内容类型：{content_type}")
        print(f"📌 目标字数：{word_count}")
        if key_points:
            print(f"📌 关键要点：{', '.join(key_points)}")
        print("=" * 60 + "\n")
        
        start_time = time.time()
        
        # 创建任务
        with self.metrics.time_operation("task_creation"):
            research_task = create_research_task(self.researcher, topic_info)
            write_task = create_write_task(
                self.writer,
                topic_info,
                context=[research_task]
            )
            edit_task = create_edit_task(
                self.editor,
                context=[write_task]
            )
            seo_task = create_seo_task(
                self.seo_specialist,
                context=[write_task]
            )
            fact_check_task = create_fact_check_task(
                self.fact_checker,
                context=[write_task]
            )
            revise_task = create_revise_task(
                self.writer,
                topic_info,
                context=[write_task, edit_task, seo_task, fact_check_task]
            )
        
        # 创建 Crew
        crew = Crew(
            agents=[
                self.researcher,
                self.writer,
                self.editor,
                self.seo_specialist,
                self.fact_checker
            ],
            tasks=[
                research_task,
                write_task,
                edit_task,
                seo_task,
                fact_check_task,
                revise_task
            ],
            process=Process.sequential,  # 顺序执行
            verbose=self.verbose,
            # max_rpm=settings.max_rpm  # 限制每分钟请求数
        )
        
        # 执行 Crew
        print("\n🔄 开始执行创作流程...\n")
        
        try:
            with self.metrics.time_operation("crew_execution"):
                result = crew.kickoff()
            
            self.metrics.record_task_status("content_creation", "completed")
            
        except Exception as e:
            self.metrics.record_task_status("content_creation", "failed")
            raise e
        
        # 计算耗时
        duration = time.time() - start_time
        
        # 整理输出
        output = {
            "article": str(result),
            "metadata": {
                "topic": topic,
                "target_audience": target_audience,
                "content_type": content_type,
                "word_count": word_count,
                "duration_seconds": round(duration, 1),
                "agents_involved": [
                    "Researcher",
                    "Writer",
                    "Editor",
                    "SEO Specialist",
                    "Fact Checker"
                ]
            }
        }
        
        print("\n" + "=" * 60)
        print(f"✅ 创作完成！耗时 {duration:.1f} 秒")
        print("=" * 60)
        
        return output


def run_demo():
    """运行演示"""
    crew = ContentCreationCrew(verbose=True)
    
    result = crew.create_content(
        topic="大语言模型在企业中的应用实践",
        target_audience="企业技术负责人和AI实践者",
        content_type="技术博客",
        word_count=2000,
        key_points=[
            "大模型应用场景概述",
            "落地实施的关键挑战",
            "成功案例分析",
            "最佳实践建议"
        ],
        style="专业深入，结合实际案例"
    )
    
    print("\n📄 生成的文章：")
    print("-" * 60)
    print(result["article"][:2000] + "..." if len(result["article"]) > 2000 else result["article"])
    print("-" * 60)
    
    return result


if __name__ == "__main__":
    run_demo()
