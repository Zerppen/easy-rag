#!/usr/bin/env python
"""
项目启动脚本
"""
import os
import sys

# 设置环境变量（从 .env 加载）
os.environ.update({
    "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
    "CHROMA_PERSIST_DIR": os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
    "MCP_HOOK_ENABLED": os.getenv("MCP_HOOK_ENABLED", "true").lower() == "true"
})

print("🚀 RAG API 服务启动中...")
print(f"📍 服务地址: http://{os.getenv('HOST', '0.0.0.0')}:{os.getenv('PORT', 8000)}")
print(f"🤖 LLM: {os.getenv('OPENAI_MODEL', 'simulation')}")
print(f"📦 向量库路径: {os.getenv('CHROMA_PERSIST_DIR', './chroma_db')}")
print("="*50)

from app.main import app
import uvicorn

uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", 8000)))
