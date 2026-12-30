"""
Tool Calling核心：定义向量检索工具，协调Subagent工作流
"""
from typing import List, Dict, Any
from llm_sim import SimulatedLLM
from vector_db import VectorDatabase

class VectorDBTool:
    def __init__(self, vector_db: VectorDatabase, llm: SimulatedLLM):
        self.vector_db = vector_db
        self.llm = llm
    
    def _retrieve(self, query: str, k: int = 5) -> str:
        """内部检索逻辑"""
        results = self.vector_db.retrieve(query, k)
        texts = "\n\n".join([doc["content"] for doc in results])
        return texts
    
    def run(self, query: str, top_k_target: int = 10) -> Dict[str, Any]:
        """
        Tool Calling执行流程：
        1. 向量库检索
        2. 判断是否达到Top-K
        3. 未达标时触发MCP Hook扩广 + 重排序
        4. 返回融合结果
        """
        # Step 1: 初始检索
        raw_results = self._retrieve(query, k=top_k_target)
        retrieved_count = self.vector_db.get_count(query, top_k_target)
        
        # Step 2: Top-K未达处理
        if retrieved_count < top_k_target:
            print(f"[Tool Calling] ⚠️ 召回不足 ({retrieved_count} < {top_k_target})，启动降级处理")
            
            # Skill C: 重排序精炼
            refined = self.llm.refine_retrieval(raw_results)
            
            # MCP Hook: 扩广数据源
            broader = mcp_hook.broaden_source(query)
            
            # 融合结果
            fused = f"【精炼向量库结果】\n{refined}\n\n【MCP Hook扩广结果】\n{broader}"
            return {"status": "fallback", "context": fused}
        else:
            return {"status": "success", "context": raw_results}

# MCP Hook扩广逻辑（独立模块）
class MCPHook:
    @staticmethod
    def broaden_source(query: str) -> str:
        """模拟MCP Hook接入外部数据源扩广检索"""
        broader_texts = []
        keywords = ["产品", "路线图", "更新", "AI", "自动化", "2024", "2025"]
        for kw in keywords:
            if kw in query:
                broader_texts.append(f"[扩广来源] 关于{kw}的补充信息：公司持续迭代产品，重点关注智能化与自动化方向。")
        return "\n\n".join(broader_texts) if broader_texts else "[扩广来源] 未匹配到外部关键词，仅依赖向量库结果。"
