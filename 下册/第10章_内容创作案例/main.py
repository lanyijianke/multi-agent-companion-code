#!/usr/bin/env python3
"""
内容创作智能体系统 - 命令行入口

使用方法：
    python main.py                    # 交互模式
    python main.py --topic "主题"     # 直接指定主题
    python main.py --demo             # 运行演示

示例：
    python main.py --topic "人工智能发展趋势"
    python main.py --topic "Python最佳实践" --type "技术博客" --words 3000
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# 确保能导入本地模块
sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from crew import ContentCreationCrew
from utils import get_global_metrics, get_global_tracker


def save_result(result: dict, output_dir: str = "output") -> str:
    """
    保存创作结果到文件
    
    Args:
        result: 创作结果
        output_dir: 输出目录
        
    Returns:
        保存的文件路径
    """
    # 确保输出目录存在
    output_path = Path(__file__).parent / output_dir
    output_path.mkdir(exist_ok=True)
    
    # 生成文件名
    topic = result["metadata"]["topic"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # 清理文件名中的非法字符
    safe_topic = "".join(c if c.isalnum() or c in "_ -" else "_" for c in topic)[:30]
    filename = f"{timestamp}_{safe_topic}.md"
    
    filepath = output_path / filename
    
    # 构建文件内容
    content = f"""# {topic}

> 生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
> 内容类型：{result['metadata']['content_type']}
> 目标受众：{result['metadata']['target_audience']}
> 生成耗时：{result['metadata']['duration_seconds']} 秒

---

{result['article']}
"""
    
    # 写入文件
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    return str(filepath)


def interactive_mode():
    """交互模式"""
    print("\n" + "=" * 60)
    print("🎨 AI 内容创作工作室")
    print("=" * 60)
    print("\n欢迎使用 AI 内容创作系统！")
    print("我将帮助你创作高质量的技术文章。\n")
    
    # 获取主题
    topic = input("📝 请输入文章主题（必填）：").strip()
    if not topic:
        print("❌ 主题不能为空")
        return
    
    # 获取可选参数
    print("\n以下为可选参数，直接回车使用默认值：\n")
    
    target_audience = input("👥 目标受众 [技术开发者和AI爱好者]：").strip()
    target_audience = target_audience or "技术开发者和AI爱好者"
    
    content_type = input("📋 内容类型 [技术博客]：").strip()
    content_type = content_type or "技术博客"
    
    word_count_str = input("📏 目标字数 [2000]：").strip()
    try:
        word_count = int(word_count_str) if word_count_str else 2000
    except ValueError:
        word_count = 2000
    
    key_points_str = input("🎯 关键要点（逗号分隔，可选）：").strip()
    key_points = [p.strip() for p in key_points_str.split(",") if p.strip()] if key_points_str else []
    
    style = input("✨ 写作风格 [专业但易懂]：").strip()
    style = style or "专业但易懂"
    
    # 确认
    print("\n" + "-" * 40)
    print("📋 创作参数确认：")
    print(f"   主题：{topic}")
    print(f"   受众：{target_audience}")
    print(f"   类型：{content_type}")
    print(f"   字数：{word_count}")
    if key_points:
        print(f"   要点：{', '.join(key_points)}")
    print(f"   风格：{style}")
    print("-" * 40)
    
    confirm = input("\n确认开始创作？[Y/n]：").strip().lower()
    if confirm == 'n':
        print("已取消")
        return
    
    # 执行创作
    crew = ContentCreationCrew(verbose=True)
    
    try:
        result = crew.create_content(
            topic=topic,
            target_audience=target_audience,
            content_type=content_type,
            word_count=word_count,
            key_points=key_points,
            style=style
        )
        
        # 保存结果
        filepath = save_result(result)
        print(f"\n💾 文章已保存至：{filepath}")
        
        # 打印统计
        get_global_metrics().print_summary()
        get_global_tracker().print_summary()
        
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
    except Exception as e:
        print(f"\n❌ 创作过程中出错：{e}")
        raise


def direct_mode(args):
    """直接模式"""
    crew = ContentCreationCrew(verbose=True)
    
    key_points = args.key_points.split(",") if args.key_points else []
    
    result = crew.create_content(
        topic=args.topic,
        target_audience=args.audience,
        content_type=args.type,
        word_count=args.words,
        key_points=key_points,
        style=args.style
    )
    
    # 保存结果
    filepath = save_result(result)
    print(f"\n💾 文章已保存至：{filepath}")
    
    # 打印统计
    get_global_metrics().print_summary()
    get_global_tracker().print_summary()
    
    return result


def demo_mode():
    """演示模式"""
    print("\n🎯 运行演示模式...\n")
    
    crew = ContentCreationCrew(verbose=True)
    
    result = crew.create_content(
        topic="多智能体协作系统的设计与实现",
        target_audience="AI开发者和架构师",
        content_type="技术博客",
        word_count=1500,
        key_points=[
            "多智能体系统概述",
            "主流框架对比",
            "设计最佳实践"
        ],
        style="深入浅出，图文并茂"
    )
    
    # 保存结果
    filepath = save_result(result)
    print(f"\n💾 文章已保存至：{filepath}")
    
    # 打印统计
    get_global_metrics().print_summary()
    get_global_tracker().print_summary()
    
    return result


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="AI 内容创作工作室 - 使用多智能体协作生成高质量内容",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py                                    # 交互模式
  python main.py --topic "AI发展趋势"              # 指定主题
  python main.py --topic "Python教程" --words 3000 # 指定主题和字数
  python main.py --demo                            # 运行演示
        """
    )
    
    parser.add_argument(
        "--topic", "-t",
        type=str,
        help="文章主题"
    )
    parser.add_argument(
        "--audience", "-a",
        type=str,
        default="技术开发者和AI爱好者",
        help="目标受众（默认：技术开发者和AI爱好者）"
    )
    parser.add_argument(
        "--type",
        type=str,
        default="技术博客",
        help="内容类型（默认：技术博客）"
    )
    parser.add_argument(
        "--words", "-w",
        type=int,
        default=2000,
        help="目标字数（默认：2000）"
    )
    parser.add_argument(
        "--key-points", "-k",
        type=str,
        default="",
        help="关键要点，逗号分隔"
    )
    parser.add_argument(
        "--style", "-s",
        type=str,
        default="专业但易懂",
        help="写作风格（默认：专业但易懂）"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="运行演示模式"
    )
    
    args = parser.parse_args()
    
    # 验证配置
    if not settings.validate():
        print("\n请先配置 model_configs.json 或设置环境变量后再运行。")
        sys.exit(1)
    
    print(f"\n📋 搜索模式：{'模拟数据' if settings.search.use_mock else '真实API'}")
    
    # 选择运行模式
    if args.demo:
        demo_mode()
    elif args.topic:
        direct_mode(args)
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
