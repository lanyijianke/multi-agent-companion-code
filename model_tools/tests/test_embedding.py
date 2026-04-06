#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试火山引擎embedding API是否可访问
"""

import sys
import os

# 添加项目根目录到路径，以便导入model_tools
current_dir = os.path.dirname(__file__)  # tests目录
project_root = os.path.dirname(os.path.dirname(current_dir))  # companion_code目录
sys.path.insert(0, project_root)

try:
    from model_tools.model_client import create_client
    from model_tools.env_manager import EnvironmentManager
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    print("请确保从项目根目录运行此测试")
    sys.exit(1)

def test_volc_embedding():
    """测试火山引擎embedding"""
    print("🔍 测试火山引擎embedding API...")

    try:
        client = create_client("volc_engine")
        print("✅ 客户端创建成功")

        # 测试embedding
        text = "Hello, this is a test for embedding."
        print(f"📝 测试文本: {text}")

        embedding = client.get_embeddings(text)
        print(f"✅ Embedding获取成功，维度: {len(embedding) if embedding else 0}")
        print(f"📊 前5个值: {embedding[:5] if embedding else 'N/A'}")

    except Exception as e:
        print(f"❌ 火山引擎embedding测试失败: {e}")
        return False

    return True

def test_openai_embedding():
    """测试OpenAI embedding（如果配置了）"""
    print("\n🔍 测试OpenAI embedding API...")

    try:
        # 检查是否有OpenAI配置
        from env_manager import EnvironmentManager
        config = EnvironmentManager.get_model_config("openai")
        if not config.get("api_key"):
            print("⚠️  OpenAI API key未配置，跳过测试")
            return False

        client = create_client("openai")
        print("✅ OpenAI客户端创建成功")

        # 测试embedding
        text = "Hello, this is a test for embedding."
        print(f"📝 测试文本: {text}")

        embedding = client.get_embeddings(text)
        print(f"✅ Embedding获取成功，维度: {len(embedding) if embedding else 0}")
        print(f"📊 前5个值: {embedding[:5] if embedding else 'N/A'}")

    except Exception as e:
        print(f"❌ OpenAI embedding测试失败: {e}")
        return False

    return True

def test_vectorengine_embedding():
    """测试VectorEngine embedding"""
    print("\n🔍 测试VectorEngine embedding API...")

    try:
        client = create_client("vectorengine")
        print("✅ VectorEngine客户端创建成功")

        # 测试embedding
        text = "Hello, this is a test for embedding."
        print(f"📝 测试文本: {text}")

        embedding = client.get_embeddings(text)
        print(f"✅ Embedding获取成功，维度: {len(embedding) if embedding else 0}")
        print(f"📊 前5个值: {embedding[:5] if embedding else 'N/A'}")

    except Exception as e:
        print(f"❌ VectorEngine embedding测试失败: {e}")
        return False

    return True

def main():
    """主函数"""
    print("🚀 Embedding API 连通性测试\n")

    # 设置配置文件路径
    config_file = os.path.join(project_root, "model_configs.json")
    os.environ["MODEL_CONFIG_FILE"] = config_file

    results = []

    # 测试各个服务商
    results.append(("火山引擎", test_volc_embedding()))
    results.append(("OpenAI", test_openai_embedding()))
    results.append(("VectorEngine", test_vectorengine_embedding()))

    print("\n" + "="*50)
    print("📊 测试结果汇总:")
    for provider, success in results:
        status = "✅ 可用" if success else "❌ 不可用"
        print(f"   {provider}: {status}")

    available_count = sum(1 for _, success in results if success)
    print(f"\n🎯 可用服务商数量: {available_count}/{len(results)}")

    if available_count == 0:
        print("⚠️  所有embedding服务都不可用，系统将使用关键词搜索模式")
    else:
        print("✅ 至少有一个embedding服务可用")

if __name__ == "__main__":
    main()