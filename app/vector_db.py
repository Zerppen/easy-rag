"""
向量库封装：支持提前Embedding、检索、索引管理
"""
from typing import List, Dict
from chromadb.blanka_client import Chroma
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import os

class VectorDatabase:
    def __init__(self, embedding_model="sentence-transformers/text-embedding-3-small", persist_directory="./chroma_db"):
        self.embedding_model = embedding_model
        self.persist_directory = persist_directory
        self.client = Chroma(
            embedding_function=lambda text: embedding_model.encode([text])[0],
            persist_directory=persist_directory,
            settings={"http_port": 8164}
        )
        os.makedirs(persist_directory, exist_ok=True)
    
    def add_documents(self, documents: List[Dict]) -> None:
        """Skill B：提前Embedding并入库"""
        embeddings = [self.embedding_model.encode(doc["content"])[0] for doc in documents]
        self.client.add(
            documents=documents,
            metadatas=[{**doc["metadata"], "chunk_id": str(i)} for i, doc in enumerate(documents)],
            embeddings=embeddings
        )
        print(f"[VectorDB] 已入库 {len(documents)} 个分块数据")
    
    def retrieve(self, query: str, k: int = 5) -> List[Dict]:
        """检索Top-K结果"""
        results = self.client.query(
            query=query,
            n_results=k,
            include_metadata=True
        )
        return results[0]
    
    def get_count(self, query: str, k: int) -> int:
        """返回实际召回数量（用于判断Top-K是否达标）"""
        return len(self.retrieve(query, k))
