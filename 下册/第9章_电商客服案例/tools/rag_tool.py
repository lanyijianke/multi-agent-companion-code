import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
try:
    from config import get_siliconflow_config
except ImportError:
    import sys
    sys.path.append("..")
    from config import get_siliconflow_config

# 1. 初始化 Embedding 模型 (SiliconFlow BGE-M3)
sf_config = get_siliconflow_config()
embeddings = OpenAIEmbeddings(
    model=sf_config.get("embedding_model", "Pro/BAAI/bge-m3"),
    openai_api_key=sf_config.get("api_key"),
    openai_api_base=sf_config.get("base_url"),
    check_embedding_ctx_length=False
)

# 2. 初始化向量存储 (FAISS)
documents = [
    "退货政策：商品签收7天内可无理由退货，但在商品未拆封的情况下。运费由买家承担。",
    "发货规则：一般订单在24小时内发货，预售商品以详情页为准。",
    "VIP权益：金牌会员享受免费上门取件退货服务。",
    "联系方式：人工客服工作时间为每天 9:00 - 22:00。",
    "优惠券使用：满减优惠券不可叠加使用，特价商品不参与满减。"
]

# 持久化目录 (FAISS 生成的是 index.faiss 文件，保存在此目录下)
PERSIST_DIRECTORY = "faiss_index"

try:
    if os.path.exists(PERSIST_DIRECTORY):
        # 加载现有索引
        # 注意: 允许反序列化是安全的，因为文件是我们自己生成的
        vector_store = FAISS.load_local(
            PERSIST_DIRECTORY, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    else:
        # 首次运行，创建索引
        print("✨ 正在初始化知识库（FAISS + SiliconFlow BGE-M3）...")
        vector_store = FAISS.from_texts(documents, embeddings)
        vector_store.save_local(PERSIST_DIRECTORY)
        print("✅ 知识库初始化完成")
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

except Exception as e:
    print(f"⚠️  Warning: 向量库初始化失败: {e}")
    print("请检查 SiliconFlow API 配置或网络连接")
    retriever = None

@tool
def lookup_policy(query: str):
    """
    查询退换货政策、运费规则、会员权益等知识。
    
    使用向量检索（FAISS + BGE-M3）进行语义搜索。
    """
    if not retriever:
        return "知识库服务暂时不可用，请稍后再试或联系人工客服。"
        
    try:
        docs = retriever.invoke(query)
        
        # 【可选】记录成本
        try:
            from utils.cost_tracker import get_global_cost_tracker
            cost_tracker = get_global_cost_tracker()
            cost_tracker.track_embedding_call(
                model="bge-m3",
                text=query,
                metadata={"tool": "lookup_policy"}
            )
        except ImportError:
            pass
        
        # 拼接多个检索结果
        result = "\n".join([f"- {doc.page_content}" for doc in docs])
        return result if result else "未找到相关政策，请尝试换个说法或联系人工客服。"
        
    except Exception as e:
        return f"检索时发生错误: {str(e)}，请稍后再试。"

