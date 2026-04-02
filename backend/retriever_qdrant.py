"""
Qdrant 检索器模块

包含：
- QdrantHybridRetriever: 混合检索器（向量 + 关键词）
- get_qdrant_retriever: 获取 Qdrant 检索器

特点：
- 支持向量检索
- 支持 category 元数据过滤
- 支持 Rerank 重排序
- 本地部署，无网络延迟
"""
import logging
from typing import List, Optional, Any

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_qdrant import QdrantVectorStore

from config import (
    QDRANT_PATH,
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION_NAME,
    QDRANT_URL,
    QDRANT_API_KEY,
)
from ingest_common import get_embeddings_model
from reranker import create_rerank_retriever

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========== 全局缓存，避免重复创建连接 ==========
_qdrant_vectorstore: Optional[Any] = None


def _get_cached_vectorstore():
    """获取缓存的 Qdrant VectorStore（单例模式）"""
    global _qdrant_vectorstore
    
    if _qdrant_vectorstore is not None:
        logger.debug("Using cached Qdrant VectorStore")
        return _qdrant_vectorstore
    
    logger.info("Creating Qdrant VectorStore (first time, will be cached)")
    embedding = get_embeddings_model()
    
    if QDRANT_URL and QDRANT_API_KEY:
        _qdrant_vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embedding,
            collection_name=QDRANT_COLLECTION_NAME,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
        )
    elif QDRANT_HOST:
        _qdrant_vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embedding,
            collection_name=QDRANT_COLLECTION_NAME,
            host=QDRANT_HOST,
            port=QDRANT_PORT,
        )
    else:
        _qdrant_vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embedding,
            collection_name=QDRANT_COLLECTION_NAME,
            path=QDRANT_PATH,
        )
    
    logger.info("✅ Qdrant VectorStore created and cached")
    return _qdrant_vectorstore


class QdrantHybridRetriever(BaseRetriever):
    """
    Qdrant 混合检索器
    支持向量检索 + category 元数据过滤
    """
    
    vectorstore: Any  # QdrantVectorStore
    k: int = 10
    category: Optional[str] = None  # 分类过滤（rule/methodology/practice/analysis）
    
    model_config = {"arbitrary_types_allowed": True}  # Pydantic v2 风格
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        向量检索 + 可选的 category 过滤
        """
        # 构建过滤条件
        qdrant_filter = None
        if self.category and self.category != "general":
            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key="metadata.category",
                        match=MatchValue(value=self.category),
                    )
                ]
            )
            logger.info(f"Applying category filter: {self.category}")
        
        # 调用 QdrantVectorStore 的 similarity_search
        if qdrant_filter:
            docs = self.vectorstore.similarity_search(
                query=query,
                k=self.k,
                filter=qdrant_filter,
            )
        else:
            docs = self.vectorstore.similarity_search(
                query=query,
                k=self.k,
            )
        
        logger.info(f"Qdrant search returned {len(docs)} documents (category={self.category})")
        return docs


def create_qdrant_hybrid_retriever(
    vectorstore: Any, 
    k: int = 10,
    category: Optional[str] = None,
) -> QdrantHybridRetriever:
    """
    创建 Qdrant 混合检索器
    
    Args:
        vectorstore: QdrantVectorStore 实例
        k: 返回的文档数量
        category: 分类过滤（rule/methodology/practice/analysis/general）
        
    Returns:
        QdrantHybridRetriever 实例
    """
    return QdrantHybridRetriever(
        vectorstore=vectorstore, 
        k=k,
        category=category,
    )


def get_qdrant_client() -> QdrantClient:
    """
    获取 Qdrant 客户端
    优先级：云服务 > Docker/服务器 > 本地文件持久化
    """
    if QDRANT_URL and QDRANT_API_KEY:
        logger.info(f"Connecting to Qdrant Cloud: {QDRANT_URL}")
        return QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
        )
    elif QDRANT_HOST:
        logger.info(f"Connecting to Qdrant server: {QDRANT_HOST}:{QDRANT_PORT}")
        return QdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
        )
    else:
        # 本地文件持久化（推荐，不需要 Docker）
        logger.info(f"Using local file storage: {QDRANT_PATH}")
        return QdrantClient(path=QDRANT_PATH)


def get_qdrant_retriever(
    top_n: int = 5,
    category: Optional[str] = None,
    use_rerank: bool = True,
) -> BaseRetriever:
    """
    获取 Qdrant 检索器（支持 Rerank 重排序 + Category 过滤）
    
    Args:
        top_n: 最终返回的文档数量
        category: 分类过滤（rule/methodology/practice/analysis）
        use_rerank: 是否启用 Rerank 重排序
        
    Returns:
        检索器实例
    """
    # 使用缓存的 VectorStore（避免每次都重新创建连接）
    qdrant_store = _get_cached_vectorstore()
    
    # 召回数量：如果使用 Rerank，召回更多候选
    recall_k = 10 if use_rerank else top_n
    
    # 创建检索器（每次都创建新的，因为 category 可能不同）
    base_retriever = create_qdrant_hybrid_retriever(
        vectorstore=qdrant_store,
        k=recall_k,
        category=category,
    )
    
    # Rerank 重排序
    if use_rerank:
        return create_rerank_retriever(base_retriever, top_n=top_n)
    
    return base_retriever

