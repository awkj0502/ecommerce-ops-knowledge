"""
数据向量化通用模块
包含：文档加载、分块、元数据增强等共享函数

被 ingest_weaviate.py 和 ingest_qdrant.py 共同使用
"""
import logging
import os
import re
from typing import List, Optional

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from config import CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE, CATEGORY_MAPPING

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========== Embedding 模型（全局缓存，只加载一次）==========
_embeddings_model: Optional[Embeddings] = None


def get_embeddings_model() -> Embeddings:
    """
    获取向量化模型（单例模式，避免重复加载）
    使用本地 HuggingFace BGE 模型（中文优化）
    - 模型：BAAI/bge-base-zh-v1.5
    - 优点：免费、离线可用、中文效果好
    """
    global _embeddings_model
    
    # 如果已经加载过，直接返回缓存的实例
    if _embeddings_model is not None:
        return _embeddings_model
    
    # 获取项目根目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    
    # 模型缓存目录
    models_cache_dir = os.path.join(project_root, "models")
    
    if not os.path.exists(models_cache_dir):
        os.makedirs(models_cache_dir)
        logger.info(f"Created models cache directory: {models_cache_dir}")
    
    model_name = "BAAI/bge-base-zh-v1.5"
    
    logger.info(f"Loading embedding model: {model_name} (first time, will be cached)")
    logger.info(f"Model cache directory: {models_cache_dir}")
    
    _embeddings_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True},
        cache_folder=models_cache_dir
    )
    
    logger.info("✅ Embedding model loaded and cached")
    return _embeddings_model


# ========== 关键词提取 ==========
def extract_keywords(text: str, top_n: int = 5) -> List[str]:
    """
    使用 jieba 提取中文关键词
    """
    try:
        import jieba.analyse
        keywords = jieba.analyse.extract_tags(text, topK=top_n)
        return keywords
    except ImportError:
        logger.warning("jieba not installed, skipping keyword extraction")
        return []
    except Exception as e:
        logger.warning(f"Keyword extraction failed: {e}")
        return []


def generate_summary(text: str, max_length: int = 100) -> str:
    """
    生成文本摘要（简单截取方式）
    """
    text = re.sub(r'\s+', ' ', text).strip()
    
    if len(text) <= max_length:
        return text
    
    truncated = text[:max_length]
    last_period = max(
        truncated.rfind('。'),
        truncated.rfind('！'),
        truncated.rfind('？'),
        truncated.rfind('.')
    )
    
    if last_period > max_length // 2:
        return truncated[:last_period + 1]
    
    return truncated + "..."


# ========== 文档加载 ==========
def load_local_docs() -> List[Document]:
    """
    加载本地知识库目录下的所有 Markdown 文件
    自动添加 category 元数据
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    knowledge_base_path = os.path.join(current_dir, "..", "knowledge_base")
    
    loader = DirectoryLoader(
        knowledge_base_path,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    
    docs = loader.load()
    
    # 为每个文档添加元数据
    for doc in docs:
        source_path = doc.metadata.get("source", "")
        
        # source
        if "source" not in doc.metadata or not doc.metadata["source"]:
            doc.metadata["source"] = "unknown"
        
        # title
        if "title" not in doc.metadata or not doc.metadata["title"]:
            filename = os.path.basename(source_path)
            doc.metadata["title"] = filename.replace(".md", "").replace("_", " ")
        
        # category（根据目录名自动添加）
        category = "general"
        for dir_name, cat in CATEGORY_MAPPING.items():
            if dir_name in source_path:
                category = cat
                break
        doc.metadata["category"] = category
        logger.debug(f"Document {source_path} -> category: {category}")
    
    logger.info(f"Category distribution: {_count_categories(docs)}")
    return docs


def _count_categories(docs: List[Document]) -> dict:
    """统计各分类的文档数量"""
    counts = {}
    for doc in docs:
        cat = doc.metadata.get("category", "unknown")
        counts[cat] = counts.get(cat, 0) + 1
    return counts


# ========== Markdown 标题分块 ==========
def split_markdown_by_headers(docs: List[Document]) -> List[Document]:
    """
    按 Markdown 标题分割文档，并添加 section 元数据
    """
    headers_to_split_on = [
        ("#", "header_1"),
        ("##", "header_2"),
        ("###", "header_3"),
        ("####", "header_4"),
    ]
    
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", ".", " ", ""],
    )
    
    all_chunks = []
    
    for doc in docs:
        try:
            md_chunks = md_splitter.split_text(doc.page_content)
        except Exception as e:
            logger.warning(f"Markdown split failed for {doc.metadata.get('source')}: {e}")
            md_chunks = [Document(page_content=doc.page_content, metadata={})]
        
        for chunk in md_chunks:
            if isinstance(chunk, Document):
                content = chunk.page_content
                chunk_meta = chunk.metadata
            else:
                content = str(chunk)
                chunk_meta = {}
            
            # 构建 section
            section_parts = []
            for header_key in ["header_1", "header_2", "header_3", "header_4"]:
                if header_key in chunk_meta:
                    section_parts.append(chunk_meta[header_key])
            section = " > ".join(section_parts) if section_parts else doc.metadata.get("title", "")
            
            new_metadata = {
                **doc.metadata,
                "section": section,
            }
            
            # 检查是否需要二次分割
            if len(content) > CHUNK_SIZE:
                sub_chunks = text_splitter.split_text(content)
                for i, sub_content in enumerate(sub_chunks):
                    if len(sub_content) >= MIN_CHUNK_SIZE:
                        all_chunks.append(Document(
                            page_content=sub_content,
                            metadata={
                                **new_metadata,
                                "chunk_index": i,
                            }
                        ))
            else:
                if len(content) >= MIN_CHUNK_SIZE:
                    all_chunks.append(Document(
                        page_content=content,
                        metadata=new_metadata,
                    ))
    
    logger.info(f"Split {len(docs)} docs into {len(all_chunks)} chunks")
    return all_chunks


def enrich_metadata(docs: List[Document]) -> List[Document]:
    """
    为文档添加关键词和摘要元数据
    """
    for doc in docs:
        content = doc.page_content
        
        # 提取关键词
        keywords = extract_keywords(content, top_n=5)
        doc.metadata["keywords"] = ",".join(keywords) if keywords else ""
        
        # 生成摘要
        doc.metadata["summary"] = generate_summary(content, max_length=100)
    
    logger.info(f"Enriched metadata for {len(docs)} documents")
    return docs


def prepare_documents() -> List[Document]:
    """
    完整的文档准备流程：加载 → 分块 → 元数据增强 → 过滤
    """
    # 1. 加载文档
    docs = load_local_docs()
    logger.info(f"Loaded {len(docs)} docs from local knowledge_base")
    
    # 2. 按标题分割
    logger.info(f"Splitting documents (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    docs_transformed = split_markdown_by_headers(docs)
    
    # 3. 添加关键词和摘要
    logger.info("Enriching metadata (keywords, summary)...")
    docs_transformed = enrich_metadata(docs_transformed)
    
    # 4. 过滤太短的 chunk
    docs_transformed = [doc for doc in docs_transformed if len(doc.page_content) >= MIN_CHUNK_SIZE]
    logger.info(f"After filtering: {len(docs_transformed)} chunks")
    
    # 5. 确保所有必需的元数据字段存在
    for doc in docs_transformed:
        doc.metadata.setdefault("source", "")
        doc.metadata.setdefault("title", "")
        doc.metadata.setdefault("category", "general")
        doc.metadata.setdefault("section", "")
        doc.metadata.setdefault("keywords", "")
        doc.metadata.setdefault("summary", "")
    
    # 打印示例
    if docs_transformed:
        sample = docs_transformed[0]
        logger.info(f"Sample chunk metadata: {sample.metadata}")
        logger.info(f"Sample chunk content ({len(sample.page_content)} chars): {sample.page_content[:100]}...")
    
    return docs_transformed

