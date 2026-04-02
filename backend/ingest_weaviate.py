"""
Weaviate 向量数据库 - 数据向量化脚本

使用方法：
    python ingest_weaviate.py

功能：
    1. 加载本地知识库文档
    2. 按 Markdown 标题分块
    3. 添加关键词、摘要等元数据
    4. 向量化并存入 Weaviate Cloud

配置：
    需要在 .env 文件中设置：
    - WEAVIATE_URL: Weaviate Cloud 地址
    - WEAVIATE_API_KEY: API 密钥
"""
import logging
import os

import weaviate
from weaviate.classes.init import Auth
from langchain_classic.indexes import SQLRecordManager, index
from langchain_weaviate import WeaviateVectorStore

from config import (
    WEAVIATE_URL, 
    WEAVIATE_API_KEY, 
    WEAVIATE_DOCS_INDEX_NAME,
    RECORD_MANAGER_DB_URL,
)
from ingest_common import get_embeddings_model, prepare_documents

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def ingest_docs():
    """
    将文档向量化并存入 Weaviate
    """
    if not WEAVIATE_URL or not WEAVIATE_API_KEY:
        raise ValueError("请在 .env 文件中设置 WEAVIATE_URL 和 WEAVIATE_API_KEY")
    
    # 1. 加载 Embedding 模型
    embedding = get_embeddings_model()
    
    # 2. 连接 Weaviate Cloud
    logger.info(f"Connecting to Weaviate: {WEAVIATE_URL}")
    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=WEAVIATE_URL,
        auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
        skip_init_checks=True,
    )
    logger.info(f"Weaviate connected: {client.is_ready()}")
    
    # 3. 创建 VectorStore
    vectorstore = WeaviateVectorStore(
        client=client,
        index_name=WEAVIATE_DOCS_INDEX_NAME,
        text_key="text",
        embedding=embedding,
        attributes=["source", "title", "category", "section", "keywords", "summary"],
    )
    
    # 4. Record Manager（用于增量更新）
    record_manager = SQLRecordManager(
        f"weaviate/{WEAVIATE_DOCS_INDEX_NAME}", 
        db_url=RECORD_MANAGER_DB_URL
    )
    record_manager.create_schema()
    
    # 5. 准备文档
    docs_transformed = prepare_documents()
    
    # 6. 索引到 Weaviate
    indexing_stats = index(
        docs_transformed,
        record_manager,
        vectorstore,
        cleanup="full",
        source_id_key="source",
        force_update=(os.environ.get("FORCE_UPDATE") or "false").lower() == "true",
    )
    
    logger.info(f"Indexing stats: {indexing_stats}")
    
    # 7. 查询统计
    try:
        collection = client.collections.get(WEAVIATE_DOCS_INDEX_NAME)
        count_result = collection.aggregate.over_all(total_count=True)
        logger.info(f"Total vectors in collection: {count_result.total_count}")
    except Exception as e:
        logger.warning(f"Failed to get vector count: {e}")
    finally:
        client.close()
        logger.info("Weaviate connection closed")


if __name__ == "__main__":
    ingest_docs()

