"""
FastAPI 接口测试（使用 TestClient）
"""
from fastapi.testclient import TestClient
from app.main import app
import os

def test_health_check():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "healthy"

def test_chat_success():
    client = TestClient(app)
    response = client.post("/chat", json={"message": "公司最新的产品路线图是什么？", "top_k": 8})
    assert response.status_code == 200
    data = response.json()
    assert "2025年Q1" in data["answer"]
    assert data["recall_status"] == "success"

def test_chat_fallback_topk_insufficient():
    """测试 Top-K 未达时的降级处理"""
    client = TestClient(app)
    response = client.post("/chat", json={
        "message": "2025年Q2具体发布的是哪个产品名称？", 
        "top_k": 10
    })
    assert response.status_code == 200
    data = response.json()
    assert data["recall_status"] == "fallback"
    assert data["mcp_expanded"] is True
    assert "扩广来源" in data["answer"] or "⚠️" in data["answer"]

def test_chat_invalid_input():
    client = TestClient(app)
    response = client.post("/chat", json={"message": "", "top_k": 5})
    assert response.status_code == 422  # Pydantic validation error

if __name__ == "__main__":
    test_health_check()
    test_chat_success()
    test_chat_fallback_topk_insufficient()
    test_chat_invalid_input()
    print("✅ 所有 FastAPI 接口测试通过！")
