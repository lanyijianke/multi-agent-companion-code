#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第11章 - 配置管理模块

统一管理 大模型 配置、AutoGen 运行时配置
支持从 model_configs.json 或环境变量加载配置
"""
import os
import sys
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any

# 添加 model_tools 到路径
COMPANION_CODE_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(COMPANION_CODE_ROOT))


@dataclass
class LLMConfig:
    """大模型 配置"""
    api_key: str
    base_url: str
    model: str
    temperature: float = 0.7


@dataclass
class AutoGenConfig:
    """AutoGen 运行时配置"""
    max_round: int = 12  # 最大对话轮次


class Config:
    """全局配置管理"""
    
    def __init__(self):
        self.llm: Optional[LLMConfig] = None
        self.autogen: AutoGenConfig = AutoGenConfig()
        self.verbose: bool = True
        
        self._load_config()
    
    def _find_model_configs(self) -> Optional[Path]:
        """查找 model_configs.json 文件"""
        # 优先从当前目录向上查找
        current = Path(__file__).parent
        for _ in range(5):
            config_path = current / "model_configs.json"
            if config_path.exists():
                return config_path
            current = current.parent
        
        # 检查环境变量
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
    
    def get_autogen_llm_config(self) -> Dict[str, Any]:
        """
        获取 AutoGen 格式的 大模型 配置
        
        AutoGen 需要特定格式的配置字典，这个方法将内部配置
        转换为 AutoGen 可用的格式
        """
        if not self.llm:
            raise ValueError("LLM 配置未加载，请检查 model_configs.json 或环境变量")
        
        return {
            "model": self.llm.model,
            "api_key": self.llm.api_key,
            "base_url": self.llm.base_url,
            "temperature": self.llm.temperature,
        }
    
    def validate(self) -> bool:
        """验证配置是否完整"""
        if not self.llm or not self.llm.api_key:
            print("❌ 错误: 缺少 LLM 配置")
            print("   请确保 model_configs.json 存在或设置 OPENAI_API_KEY 环境变量")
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
        print(f"   最大轮次: {settings.autogen.max_round}")
    else:
        print("❌ 配置验证失败")
