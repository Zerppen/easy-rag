"""
RAG 核心引擎：所有 Skill 以函数形式封装
"""
import os
from typing import List, Dict, Any
from config.settings import Settings
from app.vector_db import VectorDatabase
from app.tool_calling import VectorDBTool, MCPHook
from app.llm_client import LLMClient

# ===== Skill 函数化 =====
def skill_parse_documents(raw_docs: List[str]) -> List[Dict]:
    """Skill A：文档解析与语义分块"""
    chunks = []
    for doc in raw_docs:
        for para in doc.split('\n\n'):
            if para.strip():
                chunks.append({
                    "content": para.strip(),
                    "metadata": {"source": "knowledge_base", "chunk_id": len(chunks)}
                })
    return chunks

def skill_build_index(chunks: List[Dict]) -> None:
    """Skill B：提前 Embedding 与向量索引构建"""
    vector_db = VectorDatabase(
        embedding_model=Settings.EMBEDDING_MODEL,
        persist_directory=Settings.CHROMA_PERSIST_DIR
    )
    vector_db.add_documents(chunks)
    print(f"[Skill B] 索引构建完成，共 {len(chunks)} 个分块")

def skill_answer_generation(context: str, instruction: str = "") -> str:
    """Skill C：生成最终回答（委托 LLMClient）"""
    return LLMClient(
        api_key=Settings.OPENAI_API_KEY,
        model=Settings.OPENAI_MODEL,
        temperature=Settings.OPENAI_TEMPERATURE,
        base_url=Settings.OPENAI_BASE_URL
    ).generate_answer(context, instruction)

# ===== 主 RAG 流程 =====
def run_rag_pipeline(user_query: str, top_k_target: int = Settings.DEFAULT_TOP_K) -> Dict[str, Any]:
    """完整 RAG 流程：含 Top-K 未达降级处理"""
    # 初始化组件
    vector_db = VectorDatabase(
        embedding_model=Settings.EMBEDDING_MODEL,
        persist_directory=Settings.CHROMA_PERSIST_DIR
    )
    llm = LLMClient(
        api_key=Settings.OPENAI_API_KEY,
        model=Settings.OPENAI_MODEL,
        temperature=Settings.OPENAI_TEMPERATURE,
        base_url=Settings.OPENAI_BASE_URL
    )
    tool = VectorDBTool(vector_db, llm)
    
    # 加载知识库（生产环境应从文件或数据库加载）
    raw_docs = [
        "公司2024年产品线更新：发布全新企业级解决方案，支持多行业应用与定制化部署。",
        "产品路线图显示，2025年Q1将推出AI驱动的自动化工具，实现智能文档处理与数据分析。",
        "技术架构全面升级：采用微服务与云原生架构，提升高并发处理与弹性扩展能力。",
        "AI自动化工具将深度集成大语言模型能力，支持自然语言交互与业务流程自动化。"
    ]
    chunks = skill_parse_documents(raw_docs)
    skill_build_index(chunks)
    
    # 执行检索（含 Top-K 降级逻辑）
    result = tool.run(user_query, top_k_target)
    
    # 生成最终回答
    final_answer = skill_answer_generation(result["context"], f"请精准回答用户问题，引用关键信息")
    
    # 构建返回结果
    return {
        "answer": final_answer,
        "recall_status": result["status"],
        "recall_count": len(result.get("context", "")).split('\n\n') if '\n\n' in result.get("context", "") else 1,
        "top_k_target": top_k_target,
        "mcp_expanded": result["status"] == "fallback"
    }
