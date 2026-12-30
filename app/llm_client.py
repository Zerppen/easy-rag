"""
真实 LLM 客户端：集成 OpenAI API，支持环境变量配置
"""
from typing import List, Dict, Any
from openai import OpenAI
import os

class LLMClient:
    def __init__(self, api_key: str, model: str, temperature: float, base_url: str = None):
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=30)
        self.model = model
        self.temperature = temperature
    
    def generate_answer(self, context: str, instruction: str = "") -> str:
        """调用真实 LLM 生成回答"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的知识管理对话机器人。请基于以下上下文回答问题，若信息不足请明确说明。"},
                    {"role": "user", "content": f"{instruction}\n\n上下文：\n{context}"}
                ],
                temperature=self.temperature,
                max_tokens=1024
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"[LLM Error] 生成失败: {str(e)}")
            # 回退到模拟模式确保服务可用
            return self._fallback_generation(context, instruction)
    
    def refine_retrieval(self, raw_results: str) -> str:
        """重排序精炼（轻量级提示工程）"""
        prompt = f"请从以下检索结果中选出最相关、最核心的2条信息，仅返回内容：\n{raw_results}"
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=256
            )
            return response.choices[0].message.content.strip()
        except:
            return self._fallback_refinement(raw_results)
    
    def _fallback_generation(self, context: str, instruction: str) -> str:
        """LLM 不可用时的降级回答"""
        keywords = ["产品", "路线图", "AI", "自动化", "2025"]
        found = [k for k in keywords if k in context.lower()]
        base = "根据当前知识库检索到的信息：" + ("；".join(found) if found else "相关文档片段")
        return f"{base}\n⚠️ 注意：LLM 服务暂时不可用，回答基于检索结果生成，建议补充信息后重试。"
    
    def _fallback_refinement(self, raw_results: str) -> str:
        """重排序降级"""
        paras = [p.strip() for p in raw_results.split('\n\n') if p.strip()]
        return "\n\n".join(paras[:2])
