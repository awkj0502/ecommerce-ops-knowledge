"""
Reranker 重排序模块（通用，不依赖特定向量数据库）

包含：
- BGEReranker: 使用 BGE 模型对检索结果进行精排
- RerankRetriever: 带 Rerank 的检索器封装

被 retriever_weaviate.py 和 retriever_qdrant.py 共同使用
"""
import os
import logging
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from sentence_transformers import CrossEncoder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BGEReranker:
    """
    BGE Reranker 重排序器
    使用 BAAI/bge-reranker-base 模型对检索结果进行精排
    """
    
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", top_n: int = 5):
        """
        初始化 Reranker
        
        Args:
            model_name: 模型名称，推荐 BAAI/bge-reranker-base（中文效果好）
            top_n: 重排后返回的文档数量
        """
        self.top_n = top_n
        
        # 获取模型缓存目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        models_cache_dir = os.path.join(project_root, "models")
        
        if not os.path.exists(models_cache_dir):
            os.makedirs(models_cache_dir)
        
        logger.info(f"Loading BGE Reranker model: {model_name}")
        self.model = CrossEncoder(
            model_name,
            max_length=512,
            cache_folder=models_cache_dir,
        )
        logger.info("BGE Reranker model loaded successfully")
    
    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """
        对文档进行重排序
        
        Args:
            query: 用户查询
            documents: 待排序的文档列表
            
        Returns:
            重排序后的 Top-N 文档
        """
        if not documents:
            return []
        
        # 构建 query-document 对
        pairs = [[query, doc.page_content] for doc in documents]
        
        # 计算相关性分数
        scores = self.model.predict(pairs)
        
        # 将分数添加到文档 metadata
        for doc, score in zip(documents, scores):
            doc.metadata["rerank_score"] = float(score)
        
        # 按分数排序，取 Top-N
        sorted_docs = sorted(documents, key=lambda x: x.metadata["rerank_score"], reverse=True)
        
        return sorted_docs[:self.top_n]


class RerankRetriever(BaseRetriever):
    """
    带 Rerank 的检索器
    先用基础检索器召回，再用 Reranker 精排
    """
    
    base_retriever: BaseRetriever
    reranker: BGEReranker
    
    model_config = {"arbitrary_types_allowed": True}  # Pydantic v2 风格
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        检索文档：先召回，再重排
        """
        from performance import monitor
        
        # 第一阶段：基础检索（召回更多候选）
        with monitor.measure("向量检索"):
            docs = self.base_retriever.invoke(query)
        logger.info(f"Base retriever returned {len(docs)} documents")
        
        # 第二阶段：Rerank 精排
        with monitor.measure("Rerank重排序"):
            reranked_docs = self.reranker.rerank(query, docs)
        logger.info(f"Reranker returned top {len(reranked_docs)} documents")
        
        return reranked_docs


# 全局 Reranker 实例（避免重复加载模型）
_reranker_instance: Optional[BGEReranker] = None


def get_reranker(top_n: int = 5) -> BGEReranker:
    """
    获取 Reranker 单例
    """
    global _reranker_instance
    if _reranker_instance is None:
        _reranker_instance = BGEReranker(top_n=top_n)
    return _reranker_instance


def create_rerank_retriever(base_retriever: BaseRetriever, top_n: int = 5) -> RerankRetriever:
    """
    创建带 Rerank 的检索器
    
    Args:
        base_retriever: 基础检索器（如 Weaviate/Qdrant 向量检索器）
        top_n: 最终返回的文档数量
        
    Returns:
        RerankRetriever 实例
    """
    reranker = get_reranker(top_n=top_n)
    return RerankRetriever(base_retriever=base_retriever, reranker=reranker)





