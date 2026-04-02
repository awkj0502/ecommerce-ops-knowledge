"""
测试 Qdrant 检索器是否正常工作
"""
import sys
import os

# 确保 backend 目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retriever_utils import get_retriever
from config import VECTOR_DB

print(f"当前配置的向量数据库: {VECTOR_DB}")
print("-" * 50)

# 测试检索
query = "拼多多如何开店？"
print(f"测试查询: {query}")
print("-" * 50)

try:
    # 不带分类过滤
    print("1. 不带分类过滤的检索:")
    retriever = get_retriever(use_rerank=False, top_n=5, category=None)
    docs = retriever.invoke(query)
    print(f"   返回文档数: {len(docs)}")
    for i, doc in enumerate(docs[:3], 1):
        print(f"   [{i}] {doc.page_content[:100]}...")
        print(f"       metadata: {doc.metadata}")
    
    print()
    
    # 带分类过滤 (rule)
    print("2. 带分类过滤 (category=rule) 的检索:")
    retriever = get_retriever(use_rerank=False, top_n=5, category="rule")
    docs = retriever.invoke(query)
    print(f"   返回文档数: {len(docs)}")
    for i, doc in enumerate(docs[:3], 1):
        print(f"   [{i}] {doc.page_content[:100]}...")
        print(f"       metadata: {doc.metadata}")
        
except Exception as e:
    print(f"❌ 检索出错: {e}")
    import traceback
    traceback.print_exc()

