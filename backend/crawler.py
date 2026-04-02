"""
规则爬虫模块
爬取电商平台的最新规则，并保存到本地
"""
import os
import hashlib
import logging
from typing import List, Dict, Optional
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class CrawlResult:
    """爬取结果"""
    url: str
    title: str
    content: str
    content_hash: str
    crawled_at: datetime
    platform: str
    category: str


# ========== 规则源配置 ==========
# 注意：实际使用时需要替换为真实的规则页面 URL
# 这里使用示例 URL，实际爬取需要根据目标网站调整解析逻辑

RULE_SOURCES = [
    {
        "platform": "pinduoduo",
        "name": "拼多多",
        "urls": [
            # 示例：拼多多商家规则中心
            # 实际 URL 需要替换为真实的规则页面
            # "https://rule.pinduoduo.com/rule/xxx",
        ],
        "category": "rule",
    },
]

# 本地规则存储目录
RULES_DIR = Path(__file__).parent.parent / "knowledge_base" / "01_平台规则"


class RuleCrawler:
    """规则爬虫"""
    
    def __init__(self, output_dir: Path = RULES_DIR):
        self.output_dir = output_dir
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }
        os.makedirs(self.output_dir, exist_ok=True)
    
    def crawl_url(self, url: str, platform: str, category: str) -> Optional[CrawlResult]:
        """
        爬取单个 URL
        
        Args:
            url: 规则页面 URL
            platform: 平台名称
            category: 分类
            
        Returns:
            CrawlResult 或 None（失败时）
        """
        try:
            logger.info(f"Crawling: {url}")
            response = requests.get(url, headers=self.headers, timeout=30)
            response.raise_for_status()
            response.encoding = response.apparent_encoding
            
            soup = BeautifulSoup(response.text, "html.parser")
            
            # 提取标题
            title = soup.find("title")
            title_text = title.get_text().strip() if title else "未知规则"
            
            # 提取正文（需要根据实际页面结构调整）
            # 移除脚本、样式、导航等
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            
            # 尝试找到主要内容区域
            content_selectors = [
                "article", 
                ".content", 
                ".main-content", 
                "#content",
                ".rule-content",
            ]
            
            content_element = None
            for selector in content_selectors:
                content_element = soup.select_one(selector)
                if content_element:
                    break
            
            if not content_element:
                content_element = soup.find("body")
            
            # 提取文本
            content = content_element.get_text(separator="\n", strip=True) if content_element else ""
            
            # 清理多余空行
            lines = [line.strip() for line in content.split("\n") if line.strip()]
            content = "\n".join(lines)
            
            # 计算内容 hash
            content_hash = hashlib.md5(content.encode()).hexdigest()
            
            return CrawlResult(
                url=url,
                title=title_text,
                content=content,
                content_hash=content_hash,
                crawled_at=datetime.now(),
                platform=platform,
                category=category,
            )
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to crawl {url}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error parsing {url}: {e}")
            return None
    
    def crawl_all(self) -> List[CrawlResult]:
        """
        爬取所有配置的规则源
        
        Returns:
            成功爬取的结果列表
        """
        results = []
        
        for source in RULE_SOURCES:
            platform = source["platform"]
            category = source.get("category", "rule")
            
            for url in source["urls"]:
                result = self.crawl_url(url, platform, category)
                if result:
                    results.append(result)
        
        logger.info(f"Crawled {len(results)} rules from {len(RULE_SOURCES)} sources")
        return results
    
    def save_result(self, result: CrawlResult) -> Path:
        """
        保存爬取结果到文件
        
        Args:
            result: 爬取结果
            
        Returns:
            保存的文件路径
        """
        # 生成文件名
        safe_title = "".join(c for c in result.title if c.isalnum() or c in " _-").strip()
        safe_title = safe_title[:50]  # 限制长度
        filename = f"{result.platform}_{safe_title}.md"
        filepath = self.output_dir / filename
        
        # 生成 Markdown 内容
        content = f"""# {result.title}

> 来源: {result.url}
> 平台: {result.platform}
> 更新时间: {result.crawled_at.strftime('%Y-%m-%d %H:%M:%S')}

---

{result.content}
"""
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        
        logger.info(f"Saved rule to: {filepath}")
        return filepath


# ========== 从文本创建规则 ==========
# 用于手动添加或 API 获取的内容

def create_rule_from_text(
    title: str,
    content: str,
    platform: str = "pinduoduo",
    category: str = "rule",
    url: str = "manual://",
) -> CrawlResult:
    """
    从文本创建规则（用于手动添加或 API 获取的内容）
    
    Args:
        title: 规则标题
        content: 规则内容
        platform: 平台名称
        category: 分类
        url: 来源 URL
        
    Returns:
        CrawlResult 对象
    """
    content_hash = hashlib.md5(content.encode()).hexdigest()
    
    return CrawlResult(
        url=url,
        title=title,
        content=content,
        content_hash=content_hash,
        crawled_at=datetime.now(),
        platform=platform,
        category=category,
    )


# ========== 测试爬虫 ==========

def test_crawler():
    """测试爬虫功能"""
    # 创建一个测试规则
    test_rule = create_rule_from_text(
        title="测试规则",
        content="这是一个测试规则的内容。\n\n包含多行文本。",
        platform="test",
        category="rule",
    )
    
    print(f"Created test rule: {test_rule.title}")
    print(f"Content hash: {test_rule.content_hash}")
    
    # 保存测试规则
    crawler = RuleCrawler()
    filepath = crawler.save_result(test_rule)
    print(f"Saved to: {filepath}")


if __name__ == "__main__":
    test_crawler()
