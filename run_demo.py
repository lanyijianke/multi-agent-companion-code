#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多智能体开发实战书籍 - 统一Demo运行器

自动检测并使用虚拟环境和配置文件，方便运行各种Demo示例。

使用方法：
    python3 run_demo.py 上册/第6章_智能体交流与用户体验设计/context_memory.py --help
    python3 run_demo.py 上册/第6章_智能体交流与用户体验设计/context_memory.py --interactive
    python3 run_demo.py 下册/第7章_多智能体系统优化/multi_level_caching_system.py --stats

支持的选项：
    --help: 显示帮助信息
    --dry-run: 只显示将要执行的命令，不实际执行
    --no-venv: 不使用虚拟环境，直接使用系统Python
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


class DemoRunner:
    """Demo运行器"""

    def __init__(self):
        self.project_root = self._find_project_root()
        self.venv_path = self.project_root / "venv"
        self.config_file = self.project_root / "model_configs.json"

    def _find_project_root(self) -> Path:
        """查找项目根目录"""
        current = Path(__file__).parent

        # 向上查找包含model_configs.json和venv的目录
        for parent in [current] + list(current.parents):
            if (parent / "model_configs.json").exists() and (parent / "venv").exists():
                return parent

        # 如果找不到，返回当前脚本所在目录
        return current

    def _check_requirements(self) -> bool:
        """检查运行环境是否满足要求"""
        issues = []

        # 检查虚拟环境
        if not self.venv_path.exists():
            issues.append(f"未找到虚拟环境: {self.venv_path}")

        # 检查配置文件
        if not self.config_file.exists():
            issues.append(f"未找到配置文件: {self.config_file}")

        if issues:
            print("❌ 环境检查失败:")
            for issue in issues:
                print(f"   {issue}")
            return False

        print(f"✅ 项目根目录: {self.project_root}")
        print(f"✅ 虚拟环境: {self.venv_path}")
        print(f"✅ 配置文件: {self.config_file}")
        return True

    def _build_command(self, demo_script: str, args: list, use_venv: bool = True) -> list:
        """构建执行命令"""
        cmd = []

        if use_venv:
            # 直接使用虚拟环境的Python
            python_exe = self.venv_path / "bin" / "python3"
            if sys.platform == "win32":
                python_exe = self.venv_path / "Scripts" / "python.exe"

            if python_exe.exists():
                cmd.extend([str(python_exe)])
            else:
                print(f"⚠️  虚拟环境Python不存在: {python_exe}")
                cmd.extend([sys.executable])
        else:
            cmd.extend([sys.executable])

        # 添加脚本路径和参数
        cmd.extend([demo_script] + args)

        return cmd

    def run_demo(self, demo_script: str, args: list = None, use_venv: bool = True,
                 dry_run: bool = False) -> int:
        """运行Demo"""
        if args is None:
            args = []

        # 检查环境
        if not self._check_requirements():
            return 1

        # 构建命令
        cmd = self._build_command(demo_script, args, use_venv)

        print(f"\n🚀 执行命令: {' '.join(cmd)}")

        if dry_run:
            print("🔍 这是dry-run模式，不会实际执行")
            return 0

        # 执行命令
        try:
            # 设置环境变量
            env = os.environ.copy()
            env["MODEL_CONFIG_FILE"] = str(self.config_file)
            env["PYTHONPATH"] = str(self.project_root)

            result = subprocess.run(cmd, env=env, cwd=self.project_root)
            return result.returncode

        except Exception as e:
            print(f"❌ 执行失败: {e}")
            return 1


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="多智能体开发实战书籍 - 统一Demo运行器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
    # 运行上下文记忆演示
    python3 run_demo.py 上册/第6章_智能体交流与用户体验设计/context_memory.py --interactive

    # 查看帮助信息
    python3 run_demo.py 上册/第6章_智能体交流与用户体验设计/context_memory.py --help

    # 仅显示命令，不执行
    python3 run_demo.py 上册/第6章_智能体交流与用户体验设计/context_memory.py --stats --dry-run

    # 不使用虚拟环境
    python3 run_demo.py 上册/第6章_智能体交流与用户体验设计/context_memory.py --stats --no-venv
        """
    )

    parser.add_argument(
        "demo_script",
        help="要运行的Demo脚本路径"
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="传递给Demo脚本的参数"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示将要执行的命令，不实际执行"
    )
    parser.add_argument(
        "--no-venv",
        action="store_true",
        help="不使用虚拟环境，直接使用系统Python"
    )

    args = parser.parse_args()

    # 创建运行器
    runner = DemoRunner()

    # 运行Demo
    return runner.run_demo(
        args.demo_script,
        args.args,
        use_venv=not args.no_venv,
        dry_run=args.dry_run
    )


if __name__ == "__main__":
    sys.exit(main())