from langchain_openai import ChatOpenAI
from config import get_volc_engine_config
from functools import wraps
import time
import logging

logger = logging.getLogger(__name__)

def get_chat_model(temperature=0, model_name=None):
    """获取配置好的 ChatOpenAI 实例 (连接火山引擎)"""
    volc_config = get_volc_engine_config()
    
    # Use provided model_name or use config model. Raise error if neither.
    selected_model = model_name if model_name else volc_config.get("model")
    if not selected_model:
         raise ValueError("Model name not found in config (volc_engine.model) and not provided explicitly.")
    
    return ChatOpenAI(
        model=selected_model,
        openai_api_key=volc_config.get("api_key"),
        openai_api_base=volc_config.get("base_url"),
        temperature=temperature,
        streaming=True
    )


def with_retry(max_attempts=3, delay_seconds=1, backoff_factor=2):
    """
    简单的重试装饰器（带指数退避）
    
    【教学目的】
    - 演示如何应对临时性的网络/API错误
    - 生产环境中，大模型 API 可能偶发失败（限流、超时、网络波动等）
    - 简单的重试可以大幅提升系统稳定性（从 95% → 99.9%）
    
    【策略说明】
    - 指数退避：每次重试等待时间翻倍（1s → 2s → 4s）
    - 避免雪崩：防止大量请求同时重试导致服务器过载
    
    Args:
        max_attempts: 最大尝试次数（包括首次调用）
        delay_seconds: 初始重试延迟（秒）
        backoff_factor: 退避因子（每次重试延迟乘以此因子）
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay_seconds
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    
                    # 判断是否值得重试（某些错误不应重试，如：认证失败、参数错误）
                    error_msg = str(e).lower()
                    if any(keyword in error_msg for keyword in ["authentication", "invalid", "unauthorized"]):
                        logger.error(f"不可重试的错误: {str(e)}")
                        raise
                    
                    logger.warning(
                        f"🔄 调用失败 (尝试 {attempt}/{max_attempts}): {str(e)}"
                    )
                    
                    if attempt < max_attempts:
                        logger.info(f"⏳ 等待 {current_delay:.1f}秒后重试...")
                        time.sleep(current_delay)
                        current_delay *= backoff_factor  # 指数退避
                    
            # 所有重试都失败
            logger.error(f"❌ 重试 {max_attempts} 次后仍失败: {str(last_exception)}")
            raise last_exception
        
        return wrapper
    return decorator


@with_retry(max_attempts=3, delay_seconds=1)
def call_llm_safely(llm, input_data):
    """
    带重试的安全 大模型 调用
    
    【使用示例】
    from utils.model_factory import call_llm_safely
    
    result = call_llm_safely(llm, {"messages": [...]})
    """
    return llm.invoke(input_data)

