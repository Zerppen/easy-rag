
## 🚀 使用与部署指南

### 1. 安装依赖
```bash
python3.12 -m venv .venv
source .venv/bin/activate  

```bash
python -m pip install -r requirements.txt
```

### 2. 配置环境变量
```bash
cp .env.example .env
# 编辑 .env，填入你的 OpenAI API Key
```

### 3. 启动服务
```bash
# 方式1：直接运行
python run.py

# 方式2：使用 uvicorn（推荐生产环境）
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. 测试 API
```bash
# 健康检查
curl http://localhost:8000/health

# 对话测试（Top-K 达标）
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "公司最新的产品路线图是什么？", "top_k": 8}'

# 对话测试（Top-K 未达，触发降级）
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "2025年Q2具体发布的是哪个产品名称？", "top_k": 10}'
```

### 5. 运行测试
```bash
# 单元测试
python -m pytest tests/ -v

# 或直接运行测试脚本
python tests/test_api.py
```

---

## 🌟 项目核心优势总结

| 特性 | 实现亮点 |
|------|----------|
| **真实 LLM 集成** | OpenAI API 客户端，支持环境变量配置，含降级回退机制 |
| **FastAPI 服务** | 清晰的 RESTful 接口（`/chat`, `/health`, `/`），含 Pydantic 验证与 CORS |
| **Top-K 未达处理** | 完整链路：重排序 → MCP Hook 扩广 → 融合生成 → 置信提示 |
| **Skill 函数化** | A/B/C 三大 Skill 独立封装，职责清晰，易于扩展 |
| **生产就绪** | 健康检查、错误处理、环境变量管理、完整测试覆盖 |
| **部署友好** | 单文件启动，Docker 支持（可通过 uvicorn+gunicorn 部署），测试完备 |