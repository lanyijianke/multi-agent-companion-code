#!/usr/bin/env python3
"""
第8章 AutoGen框架技术深度解析 - 示例2：倒数计数底层机制

底层机制最小模型
学习目标：理解AutoGen的Core API底层机制（Runtime、Topic、Subscription）

这个示例不使用大模型，而是通过简单的数值操作展示AutoGen的核心运行机制：
- Runtime：消息循环+调度器，管理智能体生命周期
- Topic：消息的分类标签
- Subscription：订阅某类消息的声明
- RoutedAgent：可路由智能体的基类

核心概念：
1. SingleThreadedAgentRuntime - 本地单线程运行时
2. @default_subscription - 订阅默认主题
3. @message_handler - 标记消息处理函数
4. publish_message - 发布消息到主题

运行方式：
    python 02_countdown_demo.py

预期输出：
    从10倒数到1，显示消息流转过程
"""

import asyncio
from dataclasses import dataclass
from typing import Callable

from autogen_core import (
    AgentId,
    SingleThreadedAgentRuntime,
    DefaultTopicId,
    MessageContext,
    RoutedAgent,
    default_subscription,
    message_handler,
)


# ==================================================================================
# [消息定义]
# ==================================================================================
@dataclass
class Message:
    """消息数据类，用于智能体间通信
    
    在AutoGen Core API中，消息是任意数据类。
    这里我们定义一个简单的整数消息。
    """
    content: int


# ==================================================================================
# [智能体定义]
# ==================================================================================

@default_subscription  # 订阅默认主题
class Modifier(RoutedAgent):
    """倒数计数器：接收数字，减1后发布
    
    @default_subscription装饰器让智能体自动订阅默认主题。
    任何发布到默认主题的消息，这个智能体都能收到。
    """

    def __init__(self, modify_val: Callable[[int], int]) -> None:
        super().__init__("负责修改数值的智能体")
        self._modify_val = modify_val

    @message_handler  # 标记消息处理函数
    async def handle_message(self, message: Message, ctx: MessageContext) -> None:
        """处理收到的消息
        
        @message_handler装饰器标记这是消息处理函数。
        当智能体收到消息时，这个函数会被自动调用。
        """
        val = self._modify_val(message.content)
        print(f"{'-'*60}")
        print(f"[倒数计数器] 将 {message.content} 修改为 {val}")

        # 发布新消息到默认主题
        await self.publish_message(Message(content=val), DefaultTopicId())


@default_subscription  # 订阅默认主题
class Checker(RoutedAgent):
    """条件检查器：检查数值是否达到终止条件
    
    如果未达到终止条件，继续发布消息。
    如果达到终止条件，停止发布，流程自然终止。
    """

    def __init__(self, run_until: Callable[[int], bool]) -> None:
        super().__init__("负责检查条件的智能体")
        self._run_until = run_until

    @message_handler
    async def handle_message(self, message: Message, ctx: MessageContext) -> None:
        if not self._run_until(message.content):
            print(f"{'-'*60}")
            print(f"[条件检查器] {message.content} 通过检查，继续执行")
            await self.publish_message(Message(content=message.content), DefaultTopicId())
        else:
            print(f"{'-'*60}")
            print(f"[条件检查器] {message.content} 未通过检查，停止执行")
            # 不再发布消息，流程自然终止


# ==================================================================================
# [主函数]
# ==================================================================================
async def main():
    """主函数：演示Runtime的工作流程
    
    流程：
    1. 创建Runtime（消息循环+调度器）
    2. 注册智能体到Runtime
    3. 启动Runtime
    4. 发送初始消息
    5. 等待空闲（所有消息处理完毕）
    """

    print("=" * 60)
    print("AutoGen Core API - 倒数计数示例")
    print("演示：Runtime、Topic、Subscription机制")
    print("=" * 60)

    # 创建Runtime（消息循环+调度器）
    runtime = SingleThreadedAgentRuntime()

    # 注册智能体到Runtime
    # lambda工厂函数用于延迟实例化
    await Modifier.register(
        runtime,
        "modifier",
        lambda: Modifier(modify_val=lambda x: x - 1),  # 每次减1
    )
    await Checker.register(
        runtime,
        "checker",
        lambda: Checker(run_until=lambda x: x <= 1),  # 小于等于1时停止
    )

    # 启动Runtime
    runtime.start()
    print("\nRuntime已启动，开始倒数...\n")

    # 发送初始消息（从10开始）
    await runtime.send_message(Message(10), AgentId("checker", "default"))

    # 等待空闲（所有消息处理完毕）
    await runtime.stop_when_idle()

    print("\n" + "=" * 60)
    print("倒数完成！Runtime已停止。")
    print("=" * 60)


# ==================================================================================
# [入口]
# ==================================================================================
if __name__ == "__main__":
    asyncio.run(main())
