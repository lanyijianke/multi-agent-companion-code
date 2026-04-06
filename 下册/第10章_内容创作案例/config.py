"""
配置管理模块
统一管理 大模型 配置、搜索 API 配置和 CrewAI 运行时配置
"""
import os
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


@dataclass
class LLMConfig:
    """大模型 配置"""
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.7


@dataclass 
class SearchConfig:
    """搜索 API 配置"""
    use_mock: bool = True  # 默认使用模拟数据
    brave_api_key: Optional[str] = None
    google_api_key: Optional[str] = None
    google_cse_id: Optional[str] = None
    news_api_key: Optional[str] = None


@dataclass
class ContentConfig:
    """内容创作默认参数"""
    default_word_count: int = 2000
    default_content_type: str = "技术博客"
    default_target_audience: str = "技术开发者和AI爱好者"


class Config:
    """全局配置管理"""
    
    def __init__(self):
        self.llm: Optional[LLMConfig] = None
        self.search: SearchConfig = SearchConfig()
        self.content: ContentConfig = ContentConfig()
        self.verbose: bool = True
        self.max_rpm: int = 10
        
        self._load_config()
    
    def _find_model_configs(self) -> Optional[Path]:
        """查找 model_configs.json 文件"""
        # 优先从当前目录向上查找
        current = Path(__file__).parent
        for _ in range(5):  # 最多向上查找5层
            config_path = current / "model_configs.json"
            if config_path.exists():
                return config_path
            current = current.parent
        
        # 也检查环境变量
        env_path = os.environ.get("MODEL_CONFIGS_PATH")
        if env_path and Path(env_path).exists():
            return Path(env_path)
        
        return None
    
    def _load_config(self):
        """加载配置"""
        config_path = self._find_model_configs()
        
        if config_path:
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    configs = json.load(f)
                
                # 优先使用 volc_engine 或 siliconflow 配置
                llm_config = configs.get("volc_engine") or configs.get("siliconflow")
                if llm_config:
                    self.llm = LLMConfig(
                        api_key=llm_config.get("api_key", ""),
                        base_url=llm_config.get("base_url", ""),
                        model=llm_config.get("model", ""),
                        temperature=llm_config.get("temperature", 0.7)
                    )
                    print(f"✅ 配置加载成功: {config_path}")
                    print(f"   模型: {self.llm.model}")
                else:
                    print("⚠️  model_configs.json 中未找到有效的 LLM 配置")
                    
            except Exception as e:
                print(f"⚠️  配置加载失败: {e}")
        else:
            print("⚠️  未找到 model_configs.json，将使用环境变量")
            self._load_from_env()
        
        # 加载搜索配置
        self._load_search_config()
    
    def _load_from_env(self):
        """从环境变量加载配置"""
        api_key = os.environ.get("OPENAI_API_KEY", "")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        
        if api_key:
            self.llm = LLMConfig(
                api_key=api_key,
                base_url=base_url,
                model=model
            )
            print(f"✅ 从环境变量加载配置: {model}")
    
    def _load_search_config(self):
        """加载搜索 API 配置"""
        self.search.brave_api_key = os.environ.get("BRAVE_API_KEY")
        self.search.google_api_key = os.environ.get("GOOGLE_API_KEY")
        self.search.google_cse_id = os.environ.get("GOOGLE_CSE_ID")
        self.search.news_api_key = os.environ.get("NEWS_API_KEY")
        
        # 如果有任何真实 API Key，则不使用模拟模式
        if any([self.search.brave_api_key, self.search.google_api_key]):
            self.search.use_mock = False
            print("✅ 搜索 API 配置已加载，使用真实搜索")
        else:
            print("📋 无搜索 API Key，将使用模拟数据")
    
    def validate(self) -> bool:
        """验证配置是否完整"""
        if not self.llm or not self.llm.api_key:
            print("❌ 错误: 缺少 LLM 配置")
            print("   请确保 model_configs.json 存在或设置环境变量")
            return False
        return True


# 全局配置实例
settings = Config()


if __name__ == "__main__":
    # 测试配置加载
    print("\n=== 配置验证 ===")
    if settings.validate():
        print("✅ 配置验证通过")
        print(f"   LLM 模型: {settings.llm.model}")
        print(f"   搜索模式: {'模拟' if settings.search.use_mock else '真实API'}")
    else:
        print("❌ 配置验证失败")
