"""
大模型工厂模块

提供统一的 大模型 创建接口和重试机制
"""
import time
import functools
from typing import Optional, Callable, Any
from langchain_openai import ChatOpenAI

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import settings


def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    """
    获取 大模型 实例
    
    Args:
        temperature: 生成温度，默认0.7
        
    Returns:
        ChatOpenAI 实例
    """
    if not settings.llm:
        raise ValueError("LLM 配置未加载，请检查 model_configs.json")
    
    return ChatOpenAI(
        model=settings.llm.model,
        temperature=temperature,
        api_key=settings.llm.api_key,
        base_url=settings.llm.base_url
    )


def with_retry(
    max_attempts: int = 3,
    delay_seconds: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,)
) -> Callable:
    """
    重试装饰器，支持指数退避
    
    Args:
        max_attempts: 最大尝试次数
        delay_seconds: 初始延迟秒数
        backoff_factor: 退避因子
        exceptions: 需要重试的异常类型
        
    Returns:
        装饰器函数
        
    使用示例:
        @with_retry(max_attempts=3, delay_seconds=1)
        def call_llm(prompt):
            return llm.invoke(prompt)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            current_delay = delay_seconds
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        print(f"⚠️  调用失败 (尝试 {attempt + 1}/{max_attempts}): {str(e)}")
                        print(f"   等待 {current_delay:.1f} 秒后重试...")
                        time.sleep(current_delay)
                        current_delay *= backoff_factor
                    else:
                        print(f"❌ 调用失败，已达最大重试次数: {str(e)}")
            
            raise last_exception
        
        return wrapper
    return decorator


@with_retry(max_attempts=3, delay_seconds=1, backoff_factor=2)
def call_llm_safely(llm: ChatOpenAI, input_data: Any) -> Any:
    """
    带重试的安全 大模型 调用
    
    Args:
        llm: ChatOpenAI 实例
        input_data: 输入数据
        
    Returns:
        大模型 响应结果
    """
    return llm.invoke(input_data)


if __name__ == "__main__":
    # 测试 大模型 工厂
    print("=== 测试 LLM 工厂 ===")
    try:
        llm = get_llm(temperature=0.5)
        print(f"✅ LLM 创建成功: {llm.model_name}")
    except Exception as e:
        print(f"❌ LLM 创建失败: {e}")
