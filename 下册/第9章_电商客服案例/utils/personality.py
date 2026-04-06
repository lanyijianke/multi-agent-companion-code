import json
import os
from typing import Dict, Any

class PersonalityManager:
    """人格管理器：加载配置并生成系统提示词片段"""
    
    _config = None

    @classmethod
    def get_config(cls) -> Dict[str, Any]:
        if cls._config is None:
            config_path = os.path.join(os.path.dirname(__file__), "..", "database", "personality_config.json")
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cls._config = json.load(f)
            except Exception as e:
                print(f"[Warning] Failed to load personality config: {e}")
                cls._config = {}
        return cls._config

    @classmethod
    def get_persona_prompt(cls, agent_key: str) -> str:
        config = cls.get_config().get(agent_key)
        if not config:
            return ""
        
        traits = config["traits"]
        catchphrases = ", ".join([f'"{c}"' for c in config.get("catchphrases", [])])
        
        return f"""
【你的人格设定】
- 你的名字：{config['name']}
- 你的角色：{config['role']}
- 语气风格：{traits['tone']} ({traits['formality']})
- 表达特征：{traits['style']}
- 常用语示例：{catchphrases}

【重要指令】请务必在回复中贯彻以上性格特征，让对话听起来不像机器人，而是有温度的专业服务人员。
"""

def get_agent_persona(agent_key: str) -> str:
    """便捷函数：获取指定智能体的人格提示词"""
    return PersonalityManager.get_persona_prompt(agent_key)
