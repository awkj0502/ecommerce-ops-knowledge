"""
检索器统一入口模块

根据 config.py 中的 VECTOR_DB 配置自动选择对应的向量数据库检索器

支持的向量数据库：
- weaviate: Weaviate Cloud（需要网络连接）
- qdrant: Qdrant 本地部署（无网络延迟）

使用方法：
1. 修改 config.py 中的 VECTOR_DB 变量
2. 运行对应的 ingest 脚本向量化数据
3. 调用 get_retriever() 获取检索器

原有的循环导入问题说明：
chain.py → agent.py → tools.py → chain.py (循环!)
解决方案：将 get_retriever 移至此模块
chain.py → agent.py → tools.py → retriever_utils.py (无循环)
"""
import logging
from typing import Optional

from langchain_core.retrievers import BaseRetriever

from config import VECTOR_DB

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_retriever(
    use_rerank: bool = True, 
    top_n: int = 5,
    category: Optional[str] = None,
) -> BaseRetriever:
    """
    获取检索器（统一入口）
    
    根据 config.py 中的 VECTOR_DB 配置自动选择对应的向量数据库检索器
    
    Args:
        use_rerank: 是否启用 Rerank 重排序（默认启用）
        top_n: 最终返回的文档数量
        category: 分类过滤（rule/methodology/practice/analysis）
        
    Returns:
        检索器实例
        
    Raises:
        ValueError: 如果 VECTOR_DB 配置值不支持
    """
    logger.info(f"Getting retriever for VECTOR_DB={VECTOR_DB}, category={category}, use_rerank={use_rerank}")
    
    if VECTOR_DB == "weaviate":
        # 使用 Weaviate 检索器
        from retriever_weaviate import get_weaviate_retriever
        return get_weaviate_retriever(
            top_n=top_n,
            category=category,
            use_rerank=use_rerank,
        )
    
    elif VECTOR_DB == "qdrant":
        # 使用 Qdrant 检索器
        from retriever_qdrant import get_qdrant_retriever
        return get_qdrant_retriever(
            top_n=top_n,
            category=category,
            use_rerank=use_rerank,
        )
    
    else:
        raise ValueError(
            f"不支持的向量数据库: {VECTOR_DB}\n"
            f"请在 config.py 中设置 VECTOR_DB 为 'weaviate' 或 'qdrant'"
        )


# ==================== 兼容旧代码 ====================
# 以下是为了兼容其他模块中可能存在的旧导入
# 如果其他文件使用了 from retriever_utils import create_hybrid_retriever
# 这里提供兼容性导入

def create_hybrid_retriever(*args, **kwargs):
    """
    兼容旧代码的混合检索器创建函数
    根据配置自动选择对应数据库的实现
    """
    if VECTOR_DB == "weaviate":
        from retriever_weaviate import create_weaviate_hybrid_retriever
        return create_weaviate_hybrid_retriever(*args, **kwargs)
    elif VECTOR_DB == "qdrant":
        from retriever_qdrant import create_qdrant_hybrid_retriever
        return create_qdrant_hybrid_retriever(*args, **kwargs)
    else:
        raise ValueError(f"不支持的向量数据库: {VECTOR_DB}")
