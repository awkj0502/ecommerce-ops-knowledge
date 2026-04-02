"""
Qdrant 向量数据库 - 数据向量化脚本

使用方法：
    python ingest_qdrant.py

功能：
    1. 加载本地知识库文档
    2. 按 Markdown 标题分块
    3. 添加关键词、摘要等元数据
    4. 向量化并存入 Qdrant

配置：
    默认连接本地 Qdrant（localhost:6333）
    可在 .env 或 config.py 中修改：
    - QDRANT_HOST: 主机地址
    - QDRANT_PORT: 端口号
    - QDRANT_COLLECTION_NAME: Collection 名称

安装 Qdrant（本地部署）：
    pip install qdrant-client
    # 或者使用 Docker:
    # docker run -p 6333:6333 qdrant/qdrant
"""
import logging
import os

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from langchain_qdrant import QdrantVectorStore

from config import (
    QDRANT_PATH,
    QDRANT_HOST,
    QDRANT_PORT,
    QDRANT_COLLECTION_NAME,
    QDRANT_URL,
    QDRANT_API_KEY,
)
from ingest_common import get_embeddings_model, prepare_documents

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_qdrant_client() -> QdrantClient:
    """
    获取 Qdrant 客户端
    优先级：云服务 > Docker/服务器 > 本地文件持久化
    """
    if QDRANT_URL and QDRANT_API_KEY:
        # 使用 Qdrant Cloud
        logger.info(f"Connecting to Qdrant Cloud: {QDRANT_URL}")
        return QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
        )
    elif QDRANT_HOST:
        # 使用 Docker 或远程服务器
        logger.info(f"Connecting to Qdrant server: {QDRANT_HOST}:{QDRANT_PORT}")
        return QdrantClient(
            host=QDRANT_HOST,
            port=QDRANT_PORT,
        )
    else:
        # 使用本地文件持久化（推荐，不需要 Docker）
        logger.info(f"Using local file storage: {QDRANT_PATH}")
        # 确保目录存在
        os.makedirs(QDRANT_PATH, exist_ok=True)
        return QdrantClient(path=QDRANT_PATH)


def ingest_docs():
    """
    将文档向量化并存入 Qdrant
    """
    # 1. 加载 Embedding 模型
    embedding = get_embeddings_model()
    
    # 获取向量维度（BGE 模型是 768 维）
    sample_embedding = embedding.embed_query("test")
    vector_size = len(sample_embedding)
    logger.info(f"Embedding vector size: {vector_size}")
    
    # 2. 连接 Qdrant 并清理旧数据
    client = get_qdrant_client()
    
    try:
        # 检查 collection 是否存在，如果存在则删除
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]
        
        if QDRANT_COLLECTION_NAME in collection_names:
            logger.info(f"Deleting existing collection: {QDRANT_COLLECTION_NAME}")
            client.delete_collection(QDRANT_COLLECTION_NAME)
    except Exception as e:
        logger.warning(f"Failed to check/delete collection: {e}")
    finally:
        # 关闭 client，释放文件锁（本地模式需要）
        client.close()
        logger.info("Closed initial Qdrant client")
    
    # 3. 准备文档
    docs_transformed = prepare_documents()
    
    # 4. 使用 LangChain 的 QdrantVectorStore 进行向量化
    # from_documents 会自动创建 collection 并写入数据
    logger.info(f"Vectorizing {len(docs_transformed)} documents...")
    
    # 根据配置选择连接方式
    if QDRANT_URL and QDRANT_API_KEY:
        # Qdrant Cloud
        vectorstore = QdrantVectorStore.from_documents(
            documents=docs_transformed,
            embedding=embedding,
            collection_name=QDRANT_COLLECTION_NAME,
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
        )
    elif QDRANT_HOST:
        # Docker / 远程服务器
        vectorstore = QdrantVectorStore.from_documents(
            documents=docs_transformed,
            embedding=embedding,
            collection_name=QDRANT_COLLECTION_NAME,
            host=QDRANT_HOST,
            port=QDRANT_PORT,
        )
    else:
        # 本地文件持久化
        os.makedirs(QDRANT_PATH, exist_ok=True)
        vectorstore = QdrantVectorStore.from_documents(
            documents=docs_transformed,
            embedding=embedding,
            collection_name=QDRANT_COLLECTION_NAME,
            path=QDRANT_PATH,
        )
    
    # 5. 查询统计（使用 vectorstore 内部的 client）
    try:
        # QdrantVectorStore 内部有 client 属性
        collection_info = vectorstore.client.get_collection(QDRANT_COLLECTION_NAME)
        logger.info(f"Total vectors in collection: {collection_info.points_count}")
        logger.info(f"Collection status: {collection_info.status}")
    except Exception as e:
        logger.warning(f"Failed to get collection info: {e}")
    
    logger.info("✅ Qdrant ingestion completed!")


if __name__ == "__main__":
    ingest_docs()

