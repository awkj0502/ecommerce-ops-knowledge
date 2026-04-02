"""
Weaviate 检索器模块

包含：
- WeaviateHybridRetriever: 混合检索器（向量 + BM25）
- get_weaviate_retriever: 获取 Weaviate 检索器

特点：
- 支持混合检索（alpha 参数控制向量/BM25 权重）
- 支持 category 元数据过滤
- 支持 Rerank 重排序
"""
import logging
from typing import List, Optional, Any

import weaviate
from weaviate.classes.init import Auth, AdditionalConfig, Timeout
from weaviate.classes.query import Filter
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_weaviate import WeaviateVectorStore

from config import WEAVIATE_URL, WEAVIATE_API_KEY, WEAVIATE_DOCS_INDEX_NAME
from ingest_common import get_embeddings_model
from reranker import create_rerank_retriever

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Weaviate 连接配置
WEAVIATE_ADDITIONAL_CONFIG = AdditionalConfig(
    timeout=Timeout(init=30, query=60, insert=120),
)


class WeaviateHybridRetriever(BaseRetriever):
    """
    Weaviate 混合检索器
    使用 langchain_weaviate 的 similarity_search（默认混合检索）
    支持 alpha 参数控制向量/BM25 权重
    支持 category 过滤（Metadata Filter）
    """
    
    vectorstore: Any  # WeaviateVectorStore
    k: int = 10
    alpha: float = 0.5  # 0=纯BM25, 1=纯向量, 0.5=平衡
    category: Optional[str] = None  # 分类过滤（rule/methodology/practice/analysis）
    
    model_config = {"arbitrary_types_allowed": True}  # Pydantic v2 风格
    
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        混合检索：向量 + BM25 + 可选的 category 过滤
        """
        # 构建基础检索参数
        search_kwargs = {
            "query": query,
            "k": self.k,
            "alpha": self.alpha,
        }
        
        # 如果指定了 category，添加 metadata 过滤
        if self.category and self.category != "general":
            search_kwargs["filters"] = Filter.by_property("category").equal(self.category)
            logger.info(f"Applying category filter: {self.category}")
        
        # 调用 WeaviateVectorStore 的 similarity_search
        docs = self.vectorstore.similarity_search(**search_kwargs)
        logger.info(f"Weaviate hybrid search returned {len(docs)} documents (alpha={self.alpha}, category={self.category})")
        return docs


def create_weaviate_hybrid_retriever(
    vectorstore: Any, 
    k: int = 10, 
    alpha: float = 0.5,
    category: Optional[str] = None,
) -> WeaviateHybridRetriever:
    """
    创建 Weaviate 混合检索器
    
    Args:
        vectorstore: WeaviateVectorStore 实例
        k: 返回的文档数量
        alpha: 混合权重，0=纯BM25，1=纯向量，0.5=平衡
        category: 分类过滤（rule/methodology/practice/analysis/general）
        
    Returns:
        WeaviateHybridRetriever 实例
    """
    return WeaviateHybridRetriever(
        vectorstore=vectorstore, 
        k=k, 
        alpha=alpha,
        category=category,
    )


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((
        weaviate.exceptions.WeaviateConnectionError,
        weaviate.exceptions.WeaviateStartUpError,
    )),
    before_sleep=lambda retry_state: print(f"⚠️ Weaviate 连接失败，第 {retry_state.attempt_number} 次重试中...")
)
def get_weaviate_retriever(
    top_n: int = 5,
    category: Optional[str] = None,
    use_rerank: bool = True,
) -> BaseRetriever:
    """
    获取 Weaviate 检索器（支持 Rerank 重排序 + Category 过滤）
    
    Args:
        top_n: 最终返回的文档数量
        category: 分类过滤（rule/methodology/practice/analysis）
        use_rerank: 是否启用 Rerank 重排序
        
    Returns:
        检索器实例
    """
    if not WEAVIATE_URL or not WEAVIATE_API_KEY:
        raise ValueError("请在 .env 文件中设置 WEAVIATE_URL 和 WEAVIATE_API_KEY")
    
    # 连接 Weaviate
    weaviate_client = weaviate.connect_to_weaviate_cloud(
        cluster_url=WEAVIATE_URL,
        auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
        skip_init_checks=True,
        additional_config=WEAVIATE_ADDITIONAL_CONFIG,
    )
    
    # 创建 VectorStore
    weaviate_store = WeaviateVectorStore(
        client=weaviate_client,
        index_name=WEAVIATE_DOCS_INDEX_NAME,
        text_key="text",
        embedding=get_embeddings_model(),
    )
    
    # 召回数量：如果使用 Rerank，召回更多候选
    recall_k = 10 if use_rerank else top_n
    
    # 创建混合检索器
    base_retriever = create_weaviate_hybrid_retriever(
        vectorstore=weaviate_store,
        k=recall_k,
        alpha=0.5,
        category=category,
    )
    
    # Rerank 重排序
    if use_rerank:
        return create_rerank_retriever(base_retriever, top_n=top_n)
    
    return base_retriever

