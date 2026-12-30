"""
单元测试：覆盖正常流程、Top-K未达场景、MCP Hook扩广等
"""
import unittest
from llm_sim import SimulatedLLM
from vector_db import VectorDatabase
from tool_calling import VectorDBTool, MCPHook
from rag_core import (
    skill_parse_documents, 
    skill_build_index,
    run_rag_pipeline
)

class TestRAGCore(unittest.TestCase):
    
    def setUp(self):
        """测试前初始化：构建向量索引"""
        raw_docs = [
            "测试文档1：公司A的2024年战略重点在AI与自动化。",
            "测试文档2：产品路线图2025年Q2发布新一代产品。",
            "测试文档3：技术栈升级至云原生架构。"
        ]
        chunks = skill_parse_documents(raw_docs)
        skill_build_index(chunks)
    
    def test_skill_parse_documents(self):
        """测试Skill A：文档分块"""
        docs = ["段落1\n\n段落2\n\n段落3"]
        chunks = skill_parse_documents(docs)
        self.assertEqual(len(chunks), 3)
        self.assertIn("content", chunks[0])
        self.assertIn("metadata", chunks[0])
    
    def test_skill_build_index(self):
        """测试Skill B：索引构建"""
        chunks = [{"content": "测试内容", "metadata": {"id": 1}} for _ in range(5)]
        skill_build_index(chunks)
        # 验证向量库中有数据
        self.assertTrue(len(VectorDatabase().get_count("测试", 10)) > 0)
    
    def test_top_k_fallback_logic(self):
        """测试Top-K未达时的降级处理（核心场景）"""
        # 使用非常具体的查询，确保召回数量 < top_k_target
        query = "2025年Q2具体发布的是哪个产品名称？"
        result = run_rag_pipeline(query, top_k_target=10)
        
        # 验证流程执行了降级
        self.assertEqual(result["recall_status"], "fallback")
        self.assertIn("扩广来源", result["answer"])  # MCP Hook扩广痕迹
        self.assertIn("⚠️", result["answer"])  # 置信度提示
    
    def test_normal_rag_flow(self):
        """测试正常Top-K达标场景"""
        query = "公司2024年的产品路线图是什么？"
        result = run_rag_pipeline(query, top_k_target=5)
        self.assertEqual(result["recall_status"], "success")
        self.assertIn("2025年Q1", result["answer"])  # 预期信息存在
    
    def test_mcp_hook_broaden(self):
        """测试MCP Hook扩广功能"""
        broader = MCPHook.broaden_source("AI自动化工具路线图")
        self.assertIn("扩广来源", broader)
        self.assertIn("AI", broader)

if __name__ == "__main__":
    unittest.main(verbosity=2)
