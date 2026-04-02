"""测试本地文档加载，展示每个文档的 source 和 title 元数据"""
import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader

def load_local_docs():
    """加载本地知识库目录下的所有 Markdown 文件"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    knowledge_base_path = os.path.join(current_dir, "..", "knowledge_base")
    
    print(f"📁 知识库路径: {os.path.abspath(knowledge_base_path)}")
    print("-" * 60)
    
    loader = DirectoryLoader(
        knowledge_base_path,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    
    docs = loader.load()
    
    # 为每个文档添加 source 和 title 元数据
    for doc in docs:
        if "source" not in doc.metadata or not doc.metadata["source"]:
            doc.metadata["source"] = doc.metadata.get("source", "unknown")
        if "title" not in doc.metadata or not doc.metadata["title"]:
            filename = os.path.basename(doc.metadata.get("source", ""))
            doc.metadata["title"] = filename.replace(".md", "").replace("_", " ")
    
    return docs

if __name__ == "__main__":
    docs = load_local_docs()
    
    print(f"\n📚 共加载 {len(docs)} 个文档\n")
    print("=" * 80)
    
    for i, doc in enumerate(docs, 1):
        print(f"\n📄 文档 {i}:")
        print(f"   source: {doc.metadata.get('source', 'N/A')}")
        print(f"   title:  {doc.metadata.get('title', 'N/A')}")
        print(f"   内容预览: {doc.page_content[:100]}...")
        print("-" * 80)

