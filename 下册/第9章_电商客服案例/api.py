"""
FastAPI REST 接口
提供电商客服智能体系统的 HTTP API 访问方式

启动方式:
    uvicorn api:app --host 0.0.0.0 --port 8000

API 端点:
    POST /chat - 发送消息并获取AI回复
    GET /sessions/{session_id} - 获取会话历史
    DELETE /sessions/{session_id} - 删除会话
"""
import os
import sys

# 在 macOS 上解决 FAISS 的 OpenMP 冲突问题，其它平台无需设置
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# API 服务端口，可通过环境变量 API_PORT 覆盖，默认 8000
API_PORT = int(os.getenv("API_PORT", "8000"))
API_HOST = os.getenv("API_HOST", "0.0.0.0")

import uuid
from typing import Optional, List
from datetime import datetime
from contextlib import asynccontextmanager
import asyncio
from functools import partial

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse  # 【New】Import StreamingResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage
import json

from graph import graph, DB_PATH, compile_graph
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from database.mock_data import seed_data
from database.schema import init_db
from fastapi import BackgroundTasks  # 【New】Import BackgroundTasks
import threading
import time
import structlog

# Import background nodes
from nodes.summarizer import summarize_conversation
from nodes.critic import critic_node
from utils.user_system import list_users, get_user_profile  # 【New】Import list_users, get_user_profile

# Configure structured logging
def chinese_json_renderer(_, __, event_dict):
    """Custom JSON renderer with Chinese keys"""
    import json
    chinese_dict = {}
    key_mapping = {
        "event": "事件",
        "timestamp": "时间戳",
        "thread_id": "会话ID",
        "error": "错误",
        "decision": "决策"
    }
    for key, value in event_dict.items():
        chinese_key = key_mapping.get(key, key)
        chinese_dict[chinese_key] = value
    return json.dumps(chinese_dict, ensure_ascii=False)

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        chinese_json_renderer
    ],
    logger_factory=structlog.PrintLoggerFactory(),
)
logger = structlog.get_logger()



# ============ Pydantic Models ============

class ChatRequest(BaseModel):
    """对话请求"""
    message: str = Field(..., description="用户消息内容")
    session_id: Optional[str] = Field(None, description="会话ID，不提供则自动生成")
    user_id: Optional[str] = Field("guest", description="用户ID")


class ChatResponse(BaseModel):
    """对话响应"""
    session_id: str
    response: str
    intent: Optional[str] = None
    sentiment: Optional[str] = None
    timestamp: str


class SessionInfo(BaseModel):
    """会话信息"""
    session_id: str
    message_count: int
    last_message: Optional[str] = None
    created_at: Optional[str] = None


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    database: str
    version: str


# ============ Background Tasks ============

def run_background_tasks(config: dict, state_values: dict, active_graph):
    """
    后台任务执行器 (Copied and adapted from main.py)
    - 执行记忆压缩
    - 执行质量反思 (Critic)
    """
    thread_id = config["configurable"]["thread_id"]
    # logger.info("⏳ 后台任务启动", thread_id=thread_id)
    
    try:
        # 1. Run Memory Summarization
        # summary_result is {"summary": ..., "messages": [RemoveMessage...]}
        summary_result = summarize_conversation(state_values)
        
        if summary_result and (summary_result.get("summary") or summary_result.get("messages")):
            print(f"📝 [Background] Executing memory summarization summary_len={len(summary_result.get('summary', ''))}")
            # Write back state using the active graph instance
            active_graph.update_state(config, summary_result)
            
        # 2. Run Quality Reflection (Critic)
        critic_result = critic_node(state_values)
        if critic_result:
            score_data = critic_result.get("critic_score", {})
            print(f"🧐 [Background] Quality check complete result={score_data}")
            # Write back state
            active_graph.update_state(config, critic_result)
            
    except Exception as e:
        error_msg = str(e)
        if "Attempting to delete a message with an ID that doesn't exist" in error_msg:
            print(f"⚠️ [Background] Concurrency skip (Benign): {error_msg}")
        else:
            print(f"❌ [Background] Task exception: {error_msg}")


# ============ Lifespan (启动/关闭处理) ============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时初始化
    print("🚀 正在初始化电商客服API服务...")
    seed_data()
    init_db()
    
    # 【生产升级】使用 AsyncSqliteSaver 实现真正的持久化
    async with AsyncSqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        await checkpointer.setup()  # 创建表 (如不存在)
        app.state.graph = compile_graph(checkpointer)  # 注入到 app.state
        print(f"✅ SQLite 检查点数据库已连接: {DB_PATH}")
        print("✅ 服务启动完成 (使用 AsyncSqliteSaver)")
        yield
    # 关闭时清理 (async context manager 自动关闭连接)
    print("👋 服务正在关闭...")


# ============ FastAPI App ============

app = FastAPI(
    title="电商客服智能体 API",
    description="基于 LangGraph 的多智能体电商客服系统 REST API",
    version="1.0.0",
    lifespan=lifespan
)

# CORS 配置 (允许跨域访问，适合前端开发)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============ API Endpoints ============

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """健康检查端点"""
    db_exists = os.path.exists(DB_PATH)
    return HealthResponse(
        status="healthy",
        database="connected" if db_exists else "not initialized",
        version="1.0.0"
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    """
    发送消息并获取AI回复
    
    - 如果不提供 session_id，会自动生成新会话
    - 会话状态通过 SQLite 持久化，重启后可恢复
    """
    # 生成或使用提供的会话ID
    session_id = request.session_id or str(uuid.uuid4())
    
    # 获取用户信息
    user_profile = get_user_profile(request.user_id) if request.user_id and request.user_id != "guest" else None

    # 构建配置
    config = {
        "configurable": {
            "thread_id": session_id,
            "user_id": request.user_id,
            "user_profile": user_profile  # 【Core】Pass profile to graph
        }
    }
    
    
    async def event_generator():
        """Generator function for SSE events"""
        request_start_time = time.time()
        first_token_time = None
        has_logged_ttft = False
        
        logger.info("▶️ Stream started", session_id=session_id)
        
        try:
            # 1. Stream events from graph (use app.state.graph for SQLite persistence)
            active_graph = app.state.graph
            async for event in active_graph.astream_events(
                {"messages": [HumanMessage(content=request.message)]},
                config=config,
                version="v1"  # "v1" or "v2", v1 is easier for simple streaming
            ):
                kind = event["event"]
                
                # Filter for chat model stream events (where tokens live)
                if kind == "on_chat_model_stream":
                    # Track TTTF (Time To First Token)
                    if not has_logged_ttft:
                        first_token_time = time.time()
                        ttft_ms = (first_token_time - request_start_time) * 1000
                        logger.info("⚡ TTFT (First Token)", session_id=session_id, latency_ms=ttft_ms)
                        has_logged_ttft = True

                    node_name = event.get("metadata", {}).get("langgraph_node")
                    if node_name in ["presales", "aftersales", "complaint", "intent_clarify"]:
                        chunk = event["data"]["chunk"]
                        if hasattr(chunk, "content") and chunk.content:
                            yield f"data: {json.dumps({'type': 'token', 'content': chunk.content}, ensure_ascii=False)}\n\n"
                            
                # 【New】Stream Node Transitions (Thinking Process)
                elif kind == "on_chain_start":
                    node_name = event.get("metadata", {}).get("langgraph_node")
                    if node_name and node_name not in ["input_guard", "output_guard"]:
                        # Yield step event
                        # Map internal node names to user-friendly names
                        node_map = {
                            "coordinator": "🤖 协调中枢正在分析您的意图...",
                            "presales": "🛍️ 售前顾问正在思考...",
                            "aftersales": "🔧 售后专家正在处理...",
                            "complaint": "📝 投诉专员正在倾听...",
                            "presales_tools": "🔍 正在查阅商品资料...",
                            "aftersales_tools": "📦 正在查询订单系统...",
                            "complaint_tools": "📋 正在提交反馈...",
                            "intent_clarify": "🤔 正在确认您的意图..."
                        }
                        if node_name in node_map:
                             yield f"data: {json.dumps({'type': 'step', 'content': node_map[node_name]}, ensure_ascii=False)}\n\n"
                    
                # 【New】Stream Tool Execution
                elif kind == "on_tool_start":
                     yield f"data: {json.dumps({'type': 'step', 'content': f'🛠️ 正在调用工具: {event["name"]}...'}, ensure_ascii=False)}\n\n"
                            
            # 2. Stream finished, fetch final state for metadata and background tasks
            # Note: graph.get_state is sync, but we are in async generator.
            # Ideally we use AsyncGraph, but our graph is compiled as sync?
            # LangGraph: compiled graph exposes async methods if checkpointer supports it or if we just use aget_state (if available).
            # But StateGraph.compile() returns CompiledGraph which has aget_state.
            current_snapshot = await active_graph.aget_state(config)
            
            if current_snapshot.values:
                # Trigger background tasks (Manual trigger because BackgroundTasks doesn't work well with StreamingResponse? 
                # Actually it does, provided we add it to the response? No, usually with generator it's tricky.
                # Let's just run them *fire and forget* using loop.create_task or similar, 
                # BUT BackgroundTasks object passed to endpoint is tied to Response object.
                # StreamingResponse takes background argument. We can pass it there!
                # But here we are inside the generator.
                # We can just run it here if it's fast, or use asyncio.create_task.
                asyncio.create_task(
                    async_run_background_tasks(config, current_snapshot.values, active_graph)
                )
                
                # Extract Intent/Sentiment for frontend
                dialog_context = current_snapshot.values.get("dialog_context", {})
                
                final_meta = {
                    "type": "end",
                    "intent": dialog_context.get("intent"),
                    "sentiment": dialog_context.get("sentiment"),
                    "session_id": session_id
                }
                yield f"data: {json.dumps(final_meta, ensure_ascii=False)}\n\n"
                
            # Log total duration
            total_duration_ms = (time.time() - request_start_time) * 1000
            logger.info("✅ Stream finished", session_id=session_id, total_duration_ms=total_duration_ms)
                
        except Exception as e:
            logger.error("Streaming error", error=str(e), session_id=session_id)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"

    # Return StreamingResponse
    return StreamingResponse(event_generator(), media_type="text/event-stream")

async def async_run_background_tasks(config, state_values, active_graph):
    """Async wrapper for background tasks"""
    # Since background nodes (summarizer, critic) are sync, run them in executor
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, run_background_tasks, config, state_values, active_graph)


@app.get("/sessions/{session_id}", response_model=SessionInfo, tags=["Session"])
async def get_session(session_id: str):
    """
    获取会话信息
    
    返回会话的消息数量和最后一条消息
    """
    config = {"configurable": {"thread_id": session_id}}
    
    try:
        state = await app.state.graph.aget_state(config)
        
        if not state.values:
            raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")
        
        messages = state.values.get("messages", [])
        last_msg = messages[-1].content if messages else None
        
        return SessionInfo(
            session_id=session_id,
            message_count=len(messages),
            last_message=last_msg[:100] if last_msg else None  # 截断过长消息
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取会话失败: {str(e)}")


@app.get("/sessions/{session_id}/messages", tags=["Session"])
async def get_session_messages(session_id: str):
    """
    获取会话的完整消息历史
    
    返回所有消息，用于前端恢复会话时展示对话内容
    """
    config = {"configurable": {"thread_id": session_id}}
    
    try:
        state = await app.state.graph.aget_state(config)
        
        if not state.values:
            raise HTTPException(status_code=404, detail=f"会话 {session_id} 不存在")
        
        messages = state.values.get("messages", [])
        
        # 转换消息为前端可用格式
        formatted_messages = []
        for msg in messages:
            # 跳过系统消息和工具消息
            if msg.type in ["system", "tool"]:
                continue
            
            formatted_messages.append({
                "role": "user" if msg.type == "human" else "assistant",
                "content": msg.content if hasattr(msg, "content") else str(msg),
                "type": msg.type
            })
        
        return {
            "session_id": session_id,
            "messages": formatted_messages
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取消息历史失败: {str(e)}")


@app.get("/users", tags=["System"])
async def get_users():
    """
    获取可用演示用户列表
    """
    users = list_users()
    # Convert dict to list for frontend
    user_list = []
    for key, user in users.items():
        user_list.append(user)
    return user_list


@app.get("/sessions", tags=["Session"])
async def list_sessions(limit: int = 20):
    """
    列出所有会话（用于恢复历史对话）
    
    - 直接查询 SQLite checkpoints 数据库
    - 返回最近的 N 个会话
    """
    import aiosqlite
    
    sessions = []
    try:
        async with aiosqlite.connect(DB_PATH) as db:
            # 查询所有唯一的 thread_id，按最新的 checkpoint 排序
            cursor = await db.execute("""
                SELECT thread_id, MAX(checkpoint_id) as latest_checkpoint
                FROM checkpoints 
                GROUP BY thread_id 
                ORDER BY latest_checkpoint DESC 
                LIMIT ?
            """, (limit,))
            rows = await cursor.fetchall()
            
            for row in rows:
                thread_id = row[0]
                # 尝试获取更多信息（消息数量）
                try:
                    state = await app.state.graph.aget_state({"configurable": {"thread_id": thread_id}})
                    message_count = len(state.values.get("messages", [])) if state.values else 0
                    last_message = ""
                    if state.values and state.values.get("messages"):
                        last_msg = state.values["messages"][-1]
                        last_message = last_msg.content[:50] if hasattr(last_msg, "content") else ""
                except:
                    message_count = 0
                    last_message = ""
                
                sessions.append({
                    "session_id": thread_id,
                    "message_count": message_count,
                    "last_message": last_message
                })
                
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询会话列表失败: {str(e)}")
    
    return sessions


@app.delete("/sessions/{session_id}", tags=["Session"])
async def delete_session(session_id: str):
    """
    删除会话
    
    注意: SQLite checkpointer 目前不支持删除单个会话
    此端点为接口预留，实际实现需要直接操作数据库
    """
    # TODO: 实现会话删除逻辑
    # 目前 LangGraph 的 SqliteSaver 没有原生的 delete 方法
    # 需要直接操作 SQLite 数据库
    return {
        "message": f"会话 {session_id} 标记为删除（功能待实现）",
        "note": "完整实现需要直接操作 SQLite 数据库"
    }


@app.get("/", tags=["System"])
async def root():
    """API 根路径，返回欢迎信息"""
    return {
        "message": "欢迎使用电商客服智能体 API",
        "docs": "/docs",
        "health": "/health",
        "frontend": "/ui/"
    }


# ============ 静态文件服务 (前端) ============

from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# 挂载前端静态目录
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/ui", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

@app.get("/ui", include_in_schema=False)
async def serve_frontend():
    """重定向到前端页面"""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ============ 直接运行支持 ============

if __name__ == "__main__":
    import uvicorn
    print(f"🌐 前端界面: http://localhost:{API_PORT}/ui/")
    print(f"📚 API 文档: http://localhost:{API_PORT}/docs")
    uvicorn.run(app, host=API_HOST, port=API_PORT)
