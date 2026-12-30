"""
FastAPI 服务：提供 RESTful API 接口
"""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import sys
sys.path.insert(0, '.')
from app.rag_engine import run_rag_pipeline
from config.settings import Settings

app = FastAPI(
    title="RAG 对话机器人 API",
    description="提供知识检索增强生成的 RESTful 服务，含 Top-K 降级处理与 MCP Hook 扩广能力",
    version="1.0.0"
)

# CORS 配置（方便前端/移动端调用）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== 请求/响应模型 =====
class ChatRequest(BaseModel):
    message: str
    top_k: Optional[int] = Query(default=Settings.DEFAULT_TOP_K, ge=1, le=50)
    include_metadata: bool = Query(default=True)

class ChatResponse(BaseModel):
    answer: str
    recall_status: str
    recall_count: int
    top_k_target: int
    mcp_expanded: bool
    timestamp: str

# ===== API 端点 =====
@app.get("/")
async def root():
    """服务健康检查"""
    return {
        "status": "healthy",
        "service": "RAG 对话机器人",
        "version": "1.0.0",
        "llm": Settings.OPENAI_MODEL if Settings.OPENAI_API_KEY else "simulation (API Key required)"
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    核心对话接口
    :param message: 用户提问
    :param top_k: 目标召回数量（默认10）
    :param include_metadata: 是否返回元数据
    """
    try:
        # 执行 RAG 流程
        result = run_rag_pipeline(request.message, request.top_k)
        
        # 构建响应
        response = ChatResponse(
            answer=result["answer"],
            recall_status=result["recall_status"],
            recall_count=result["recall_count"],
            top_k_target=request.top_k,
            mcp_expanded=result["mcp_expanded"],
            timestamp=__import__('datetime').datetime.now().isoformat()
        )
        return response
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG processing failed: {str(e)}")

@app.get("/health")
async def health_check():
    """服务状态检查（含 LLM/向量库可用性）"""
    checks = {
        "service": "healthy",
        "llm_configured": bool(Settings.OPENAI_API_KEY),
        "vector_db_ready": os.path.exists(Settings.CHROMA_PERSIST_DIR),
        "mcp_hook_enabled": Settings.MCP_HOOK_ENABLED
    }
    return checks

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=Settings.HOST, port=Settings.PORT)
