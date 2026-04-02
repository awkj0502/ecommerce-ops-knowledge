"""
向量数据库配置文件
通过修改 VECTOR_DB 变量切换使用的向量数据库

使用方法：
1. 修改 VECTOR_DB 为 "weaviate" 或 "qdrant"
2. 运行对应的 ingest 脚本：
   - python ingest_weaviate.py  （使用 Weaviate）
   - python ingest_qdrant.py    （使用 Qdrant）
3. 启动服务后，检索器会自动根据配置选择对应的向量数据库
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ==================== 向量数据库选择 ====================
# 可选值: "weaviate", "qdrant"
# 修改此变量切换向量数据库
VECTOR_DB = "qdrant"


# ==================== Weaviate 配置 ====================
# 从 .env 文件读取
WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "")
WEAVIATE_API_KEY = os.environ.get("WEAVIATE_API_KEY", "")
WEAVIATE_DOCS_INDEX_NAME = "Ecommerce_Ops_Knowledge_BGE_zh"  # collection 名称


# ==================== Qdrant 配置 ====================
# 本地文件持久化路径（推荐，不需要 Docker）
# 数据会自动保存到这个目录，重启后数据仍然存在
QDRANT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "qdrant_data"
)
QDRANT_COLLECTION_NAME = "ecommerce_knowledge"

# 服务器模式配置（可选，如果使用 Docker 或远程服务器）
QDRANT_HOST = os.environ.get("QDRANT_HOST", "")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))

# Qdrant Cloud 配置（可选，如果使用云服务）
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")


# ==================== 通用配置 ====================
# 分块参数
CHUNK_SIZE = 300        # 二次分割阈值（超过才切割）
CHUNK_OVERLAP = 50      # 重叠字符数
MIN_CHUNK_SIZE = 30     # 最小 chunk 长度（太短的会被过滤）

# 目录名到 category 的映射（与 prompts.py 的 DomainType 对应）
CATEGORY_MAPPING = {
    "01_平台规则": "rule",
    "02_运营方法论": "methodology",
    "03_实战经验": "practice",
    "04_行业分析": "analysis",
}

# Record Manager 数据库路径
RECORD_MANAGER_DB_URL = os.environ.get("RECORD_MANAGER_DB_URL", "sqlite:///record_manager_cache.db")

