
import asyncio
import aiohttp
import os
import time
import sys

# 可通过环境变量 API_BASE_URL 覆盖，默认与 api.py 的 API_PORT（8000）保持一致
BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

async def call_chat(session):
    print(f"[{time.strftime('%X')}] 发送聊天请求 (预计耗时较长)...")
    start = time.time()
    try:
        async with session.post(f"{BASE_URL}/chat", json={"message": "你好，我想咨询一下发货时间", "user_id": "test_concurrency"}) as resp:
            data = await resp.json()
            duration = time.time() - start
            print(f"[{time.strftime('%X')}] 聊天请求完成, 耗时: {duration:.2f}s")
            return duration
    except Exception as e:
        print(f"Chat request failed: {e}")
        return 0

async def call_health(session):
    print(f"[{time.strftime('%X')}] 发送健康检查请求 (应立即返回)...")
    start = time.time()
    try:
        async with session.get(f"{BASE_URL}/health") as resp:
            await resp.json()
            duration = time.time() - start
            print(f"[{time.strftime('%X')}] 健康检查完成, 耗时: {duration:.2f}s")
            return duration
    except Exception as e:
        print(f"Health request failed: {e}")
        return 0

async def main():
    async with aiohttp.ClientSession() as session:
        # 1. 启动聊天请求
        chat_task = asyncio.create_task(call_chat(session))
        
        # 2. 等待一小会儿，确保聊天请求已经到达服务器并开始处理
        await asyncio.sleep(0.5)
        
        # 3. 启动健康检查请求
        health_duration = await call_health(session)
        
        # 4. 等待聊天结束 (可选，为了看完整日志)
        # await chat_task 
        
        if health_duration < 1.0:
            print("\n✅ 测试通过! 健康检查未被阻塞 (耗时 < 1s)")
            sys.exit(0)
        else:
            print("\n❌ 测试失败! 健康检查被阻塞 (耗时 > 1s)")
            sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main())
