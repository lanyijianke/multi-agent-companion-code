import json
import os
from pathlib import Path
from typing import Dict, Any

# 假设 model_configs.json 位于 companion_code 根目录下
# 根据当前文件结构，我们需要向上寻找
# 当前文件在 companion_code/下册/第9章_电商客服案例/config.py
# model_configs.json 在 companion_code/model_configs.json

def load_config() -> Dict[str, Any]:
    """加载模型配置文件"""
    try:
        # 获取当前文件所在目录
        current_dir = Path(__file__).resolve().parent
        # 向上寻找 companion_code 目录 (假设是第4级父目录或更具体的位置)
        # 这里采用一种更稳健的查找方式：向上查找直到找到 model_configs.json
        base_dir = current_dir
        config_path = None
        
        while base_dir != base_dir.parent:
            check_path = base_dir / "model_configs.json"
            if check_path.exists():
                config_path = check_path
                break
            base_dir = base_dir.parent
            
        if not config_path:
            # Fallback for direct execution structure
            config_path = Path("../../../model_configs.json")
            
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found at {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            return json.load(f)
            
    except Exception as e:
        print(f"Warning: Failed to load model_configs.json: {e}")
        return {}

# 加载配置
_CONFIG = load_config()

def get_volc_engine_config():
    """获取火山引擎配置 (大模型)"""
    return _CONFIG.get("volc_engine", {})

def get_siliconflow_config():
    """获取 SiliconFlow 配置 (Embedding)"""
    return _CONFIG.get("siliconflow", {})
