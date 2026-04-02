"""
规则增量更新模块
实现变更检测和增量索引
"""
import os
import json
import hashlib
import logging
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from crawler import CrawlResult, RuleCrawler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 数据存储目录
DATA_DIR = Path(__file__).parent / "data"
UPDATE_LOG_PATH = DATA_DIR / "rule_update_log.json"
HASH_CACHE_PATH = DATA_DIR / "rule_hashes.json"


@dataclass
class UpdateRecord:
    """更新记录"""
    timestamp: str
    total_crawled: int
    new_rules: int
    updated_rules: int
    unchanged_rules: int
    failed_rules: int
    details: List[Dict]


class RuleUpdater:
    """规则增量更新器"""
    
    def __init__(self):
        self.crawler = RuleCrawler()
        self._ensure_data_dir()
        self.hash_cache = self._load_hash_cache()
    
    def _ensure_data_dir(self):
        """确保数据目录存在"""
        os.makedirs(DATA_DIR, exist_ok=True)
    
    def _load_hash_cache(self) -> Dict[str, str]:
        """加载历史 hash 缓存"""
        if HASH_CACHE_PATH.exists():
            try:
                with open(HASH_CACHE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load hash cache: {e}")
        return {}
    
    def _save_hash_cache(self):
        """保存 hash 缓存"""
        try:
            with open(HASH_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(self.hash_cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save hash cache: {e}")
    
    def check_changes(
        self, results: List[CrawlResult]
    ) -> Tuple[List[CrawlResult], List[CrawlResult], List[CrawlResult]]:
        """
        检测变更
        
        Args:
            results: 爬取结果列表
            
        Returns:
            (新增, 更新, 未变化) 三个列表
        """
        new_rules = []
        updated_rules = []
        unchanged_rules = []
        
        for result in results:
            cache_key = f"{result.platform}:{result.url}"
            old_hash = self.hash_cache.get(cache_key)
            
            if old_hash is None:
                # 新规则
                new_rules.append(result)
                logger.info(f"New rule detected: {result.title}")
            elif old_hash != result.content_hash:
                # 内容有变化
                updated_rules.append(result)
                logger.info(f"Updated rule detected: {result.title}")
            else:
                # 无变化
                unchanged_rules.append(result)
                logger.debug(f"Unchanged rule: {result.title}")
        
        return new_rules, updated_rules, unchanged_rules
    
    def index_rules(self, rules: List[CrawlResult]) -> int:
        """
        将规则索引到向量数据库
        
        Args:
            rules: 要索引的规则列表
            
        Returns:
            成功索引的文档数
        """
        if not rules:
            logger.info("No rules to index")
            return 0
        
        # 转换为 LangChain Document
        documents = []
        for rule in rules:
            doc = Document(
                page_content=rule.content,
                metadata={
                    "source": rule.url,
                    "title": rule.title,
                    "platform": rule.platform,
                    "category": rule.category,
                    "crawled_at": rule.crawled_at.isoformat(),
                    "content_hash": rule.content_hash,
                }
            )
            documents.append(doc)
        
        # 分块
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        split_docs = text_splitter.split_documents(documents)
        
        logger.info(f"Split {len(documents)} documents into {len(split_docs)} chunks")
        
        # 索引到 Weaviate
        try:
            import weaviate
            from weaviate.classes.init import Auth, AdditionalConfig, Timeout
            from langchain_weaviate import WeaviateVectorStore
            from constants import WEAVIATE_DOCS_INDEX_NAME
            from ingest_common import get_embeddings_model
            
            # 获取 Weaviate 连接配置
            WEAVIATE_URL = os.environ.get("WEAVIATE_URL")
            WEAVIATE_API_KEY = os.environ.get("WEAVIATE_API_KEY")
            
            if not WEAVIATE_URL or not WEAVIATE_API_KEY:
                logger.error("Weaviate credentials not found in environment")
                return 0
            
            # 连接 Weaviate
            additional_config = AdditionalConfig(
                timeout=Timeout(init=30, query=60, insert=120),
            )
            client = weaviate.connect_to_weaviate_cloud(
                cluster_url=WEAVIATE_URL,
                auth_credentials=Auth.api_key(WEAVIATE_API_KEY),
                skip_init_checks=True,
                additional_config=additional_config,
            )
            
            embeddings = get_embeddings_model()
            
            vectorstore = WeaviateVectorStore(
                client=client,
                index_name=WEAVIATE_DOCS_INDEX_NAME,
                text_key="text",
                embedding=embeddings,
            )
            
            # 添加文档
            vectorstore.add_documents(split_docs)
            
            logger.info(f"Indexed {len(split_docs)} chunks to Weaviate")
            return len(split_docs)
            
        except Exception as e:
            logger.error(f"Failed to index rules: {e}")
            return 0
    
    def update(self, force: bool = False) -> UpdateRecord:
        """
        执行完整的更新流程
        
        Args:
            force: 是否强制更新（忽略变更检测，全部重新索引）
            
        Returns:
            更新记录
        """
        logger.info("=" * 50)
        logger.info("Starting rule update...")
        logger.info("=" * 50)
        
        # 1. 爬取规则
        results = self.crawler.crawl_all()
        
        if not results:
            logger.info("No rules crawled (check RULE_SOURCES configuration)")
            return UpdateRecord(
                timestamp=datetime.now().isoformat(),
                total_crawled=0,
                new_rules=0,
                updated_rules=0,
                unchanged_rules=0,
                failed_rules=0,
                details=[],
            )
        
        # 2. 检测变更
        if force:
            new_rules = results
            updated_rules = []
            unchanged_rules = []
            logger.info("Force update: all rules will be re-indexed")
        else:
            new_rules, updated_rules, unchanged_rules = self.check_changes(results)
        
        # 3. 保存并索引变化的规则
        rules_to_index = new_rules + updated_rules
        indexed_count = 0
        
        details = []
        for rule in rules_to_index:
            # 保存到文件
            filepath = self.crawler.save_result(rule)
            
            details.append({
                "title": rule.title,
                "url": rule.url,
                "platform": rule.platform,
                "status": "new" if rule in new_rules else "updated",
                "filepath": str(filepath),
            })
        
        # 批量索引
        if rules_to_index:
            indexed_count = self.index_rules(rules_to_index)
        
        # 4. 更新 hash 缓存
        for result in results:
            cache_key = f"{result.platform}:{result.url}"
            self.hash_cache[cache_key] = result.content_hash
        self._save_hash_cache()
        
        # 5. 记录更新日志
        record = UpdateRecord(
            timestamp=datetime.now().isoformat(),
            total_crawled=len(results),
            new_rules=len(new_rules),
            updated_rules=len(updated_rules),
            unchanged_rules=len(unchanged_rules),
            failed_rules=0,
            details=details,
        )
        
        self._save_update_log(record)
        
        logger.info("=" * 50)
        logger.info(
            f"Update completed: {len(new_rules)} new, "
            f"{len(updated_rules)} updated, "
            f"{len(unchanged_rules)} unchanged, "
            f"{indexed_count} chunks indexed"
        )
        logger.info("=" * 50)
        
        return record
    
    def _save_update_log(self, record: UpdateRecord):
        """保存更新日志"""
        logs = []
        if UPDATE_LOG_PATH.exists():
            try:
                with open(UPDATE_LOG_PATH, "r", encoding="utf-8") as f:
                    logs = json.load(f)
            except Exception:
                logs = []
        
        logs.append(asdict(record))
        
        # 只保留最近 100 条记录
        logs = logs[-100:]
        
        try:
            with open(UPDATE_LOG_PATH, "w", encoding="utf-8") as f:
                json.dump(logs, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save update log: {e}")
    
    def get_update_history(self, limit: int = 10) -> List[Dict]:
        """
        获取更新历史
        
        Args:
            limit: 返回的记录数量
            
        Returns:
            更新记录列表（最新的在前面）
        """
        if not UPDATE_LOG_PATH.exists():
            return []
        
        try:
            with open(UPDATE_LOG_PATH, "r", encoding="utf-8") as f:
                logs = json.load(f)
            return logs[-limit:][::-1]  # 最新的在前面
        except Exception as e:
            logger.error(f"Failed to load update history: {e}")
            return []


# ========== 命令行入口 ==========

def main():
    """命令行入口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="规则增量更新工具")
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="强制更新（忽略变更检测）"
    )
    parser.add_argument(
        "--history", "-H",
        action="store_true",
        help="查看更新历史"
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=10,
        help="历史记录数量限制"
    )
    
    args = parser.parse_args()
    
    updater = RuleUpdater()
    
    if args.history:
        history = updater.get_update_history(limit=args.limit)
        if not history:
            print("No update history found")
        else:
            for record in history:
                print(f"\n[{record['timestamp']}]")
                print(f"  Crawled: {record['total_crawled']}")
                print(f"  New: {record['new_rules']}, Updated: {record['updated_rules']}, Unchanged: {record['unchanged_rules']}")
    else:
        record = updater.update(force=args.force)
        print(f"\nUpdate completed!")
        print(f"  New: {record.new_rules}")
        print(f"  Updated: {record.updated_rules}")
        print(f"  Unchanged: {record.unchanged_rules}")


if __name__ == "__main__":
    main()
