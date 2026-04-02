"""
多数据源 Agent 工具模块
包含：知识库查询、网页抓取、数据库查询、计算器等工具
"""
import os
import re
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime

from langchain_core.tools import tool
from langchain_core.documents import Document
from pydantic import BaseModel, Field

# 无答案处理
from no_answer import (
    check_retrieval_confidence, 
    AnswerConfidence, 
    generate_friendly_no_answer
)

# 检索和 Prompt 相关（从 retriever_utils 导入以避免循环导入）
from retriever_utils import get_retriever
from prompts import classify_domain

# 性能监控
from performance import monitor

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========== 工具输入 Schema ==========

class KnowledgeQueryInput(BaseModel):
    """知识库查询输入"""
    query: str = Field(description="要查询的电商运营相关问题，如平台规则、运营策略等")


class WebScraperInput(BaseModel):
    """网页抓取输入"""
    url: str = Field(description="要抓取的网页 URL")
    extract_text: bool = Field(default=True, description="是否只提取纯文本")


class DatabaseQueryInput(BaseModel):
    """数据库查询输入"""
    query_type: str = Field(
        description="查询类型：sales（销售数据）、inventory（库存）、orders（订单）、products（商品）"
    )
    time_range: Optional[str] = Field(
        default="7d", 
        description="时间范围：1d（1天）、7d（7天）、30d（30天）、all（全部）"
    )
    product_id: Optional[str] = Field(default=None, description="商品 ID，用于查询特定商品")


class CalculatorInput(BaseModel):
    """计算器输入"""
    expression: str = Field(
        description="数学表达式，支持加减乘除、百分比等，如：100*0.3、(500-200)/500*100"
    )


# ========== 工具实现 ==========

@tool("knowledge_base_query", args_schema=KnowledgeQueryInput)
def knowledge_base_query(query: str) -> str:
    """
    查询电商运营知识库，获取平台规则、运营策略、选品方法等专业知识。
    适用于：平台政策、活动规则、运营技巧、实战经验、行业分析等问题。
    
    会自动根据问题内容识别所属领域，并优先从对应分类的文档中检索。
    """
    try:
        # ========== 自动识别领域，进行分类过滤 ==========
        with monitor.measure("领域分类"):
            domain = classify_domain(query)
            category = domain.value if domain.value != "general" else None
        logger.info(f"Knowledge query domain: {domain.value}, category filter: {category}")
        
        # ========== 向量检索（不带 Rerank）==========
        with monitor.measure("初始化Retriever"):
            # 先获取不带 Rerank 的基础检索器
            base_retriever = get_retriever(use_rerank=False, top_n=10, category=category)
        
        with monitor.measure("向量检索"):
            docs: List[Document] = base_retriever.invoke(query)
        logger.info(f"向量检索返回 {len(docs)} 个文档")
        
        # ========== Rerank 重排序 ==========
        if docs:
            with monitor.measure("Rerank重排序"):
                from reranker import get_reranker
                reranker = get_reranker(top_n=5)
                docs = reranker.rerank(query, docs)
            logger.info(f"Rerank 后保留 {len(docs)} 个文档")
        
        # 降级机制：如果分类过滤没找到，尝试不带过滤再检索一次
        if not docs and category:
            logger.info(f"No docs found with category={category}, retrying without filter")
            with monitor.measure("向量检索(无分类过滤)"):
                base_retriever = get_retriever(use_rerank=False, top_n=10, category=None)
                docs = base_retriever.invoke(query)
            if docs:
                with monitor.measure("Rerank重排序(降级)"):
                    from reranker import get_reranker
                    reranker = get_reranker(top_n=5)
                    docs = reranker.rerank(query, docs)
        
        # ========== 方案 A：检索置信度检查 ==========
        with monitor.measure("置信度检查"):
            # 尝试提取分数（如果 retriever 返回带分数的结果）
            scores = None
            if docs and hasattr(docs[0], 'metadata') and 'score' in docs[0].metadata:
                scores = [doc.metadata.get('score', 0.5) for doc in docs]
            
            confidence, reason = check_retrieval_confidence(docs, scores)
        logger.info(f"检索置信度: {confidence.value}, 原因: {reason}")
        
        # 如果置信度为无答案，直接返回友好提示
        if confidence == AnswerConfidence.NO_ANSWER:
            no_answer_result = generate_friendly_no_answer(
                question=query,
                domain=domain.value,
                reason=reason
            )
            return no_answer_result.friendly_response
        # ========== 检索置信度检查结束 ==========
        
        if not docs:
            no_answer_result = generate_friendly_no_answer(
                question=query,
                domain=domain.value,
                reason="未检索到相关文档"
            )
            return no_answer_result.friendly_response
        
        # 格式化结果
        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "未知来源")
            category_tag = doc.metadata.get("category", "")
            content = doc.page_content[:500]  # 限制长度
            results.append(f"[{i}] {content}\n   来源：{source} | 分类：{category_tag}")
        
        return "\n\n".join(results)
    
    except Exception as e:
        logger.error(f"知识库查询失败: {e}")
        return f"知识库查询出错：{str(e)}"


@tool("web_scraper", args_schema=WebScraperInput)
def web_scraper(url: str, extract_text: bool = True) -> str:
    """
    抓取网页内容，获取实时平台规则、公告、行业资讯等。
    适用于：需要最新信息、官方公告、实时规则更新的场景。
    注意：只能抓取公开可访问的网页。
    """
    try:
        import requests
        from bs4 import BeautifulSoup
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        response.encoding = response.apparent_encoding
        
        if extract_text:
            soup = BeautifulSoup(response.text, "html.parser")
            
            # 移除脚本和样式
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # 提取正文
            text = soup.get_text(separator="\n", strip=True)
            
            # 清理多余空行
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            text = "\n".join(lines)
            
            # 限制长度
            if len(text) > 3000:
                text = text[:3000] + "\n...(内容已截断)"
            
            return text
        else:
            return response.text[:5000]
    
    except requests.exceptions.Timeout:
        return "网页请求超时，请检查 URL 或稍后重试。"
    except requests.exceptions.RequestException as e:
        logger.error(f"网页抓取失败: {e}")
        return f"网页抓取失败：{str(e)}"
    except Exception as e:
        logger.error(f"网页解析失败: {e}")
        return f"网页解析失败：{str(e)}"


@tool("database_query", args_schema=DatabaseQueryInput)
def database_query(
    query_type: str, 
    time_range: str = "7d", 
    product_id: Optional[str] = None
) -> str:
    """
    查询店铺运营数据，包括销售、库存、订单等。
    适用于：数据分析、经营决策、库存管理等场景。
    
    query_type 可选值：
    - sales: 销售数据（成交额、订单量、转化率）
    - inventory: 库存数据
    - orders: 订单数据
    - products: 商品数据（访客、收藏、加购）
    """
    # 注意：这是模拟数据，实际项目中应连接真实数据库
    # 面试时可解释：因为是内部工具，这里用模拟数据演示
    
    logger.info(f"Database query: type={query_type}, range={time_range}, product={product_id}")
    
    # 时间范围转换
    range_days = {"1d": 1, "7d": 7, "30d": 30, "all": 365}.get(time_range, 7)
    
    # 模拟数据
    mock_data = {
        "sales": {
            "title": f"近 {range_days} 天销售数据",
            "data": {
                "成交额": f"¥{12580 * range_days / 7:.2f}",
                "订单量": int(45 * range_days / 7),
                "客单价": "¥279.56",
                "转化率": "3.2%",
                "退款率": "2.1%",
            }
        },
        "inventory": {
            "title": "库存概览",
            "data": {
                "总SKU数": 128,
                "库存充足": 95,
                "库存预警": 23,
                "缺货SKU": 10,
                "库存周转天数": 15.2,
            }
        },
        "orders": {
            "title": f"近 {range_days} 天订单统计",
            "data": {
                "待发货": 12,
                "已发货": int(38 * range_days / 7),
                "已完成": int(42 * range_days / 7),
                "售后中": 3,
                "平均发货时长": "18.5 小时",
            }
        },
        "products": {
            "title": "商品数据" + (f"（商品ID: {product_id}）" if product_id else "（全店）"),
            "data": {
                "商品访客": int(1520 * range_days / 7),
                "商品浏览": int(2340 * range_days / 7),
                "收藏人数": int(89 * range_days / 7),
                "加购人数": int(156 * range_days / 7),
                "点击率": "4.8%",
            }
        },
    }
    
    if query_type not in mock_data:
        return f"不支持的查询类型: {query_type}，支持的类型：sales, inventory, orders, products"
    
    result = mock_data[query_type]
    output = [f"📊 {result['title']}"]
    output.append("-" * 30)
    for key, value in result["data"].items():
        output.append(f"  • {key}: {value}")
    output.append("-" * 30)
    output.append(f"查询时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return "\n".join(output)


@tool("calculator", args_schema=CalculatorInput)
def calculator(expression: str) -> str:
    """
    进行数学计算，支持加减乘除、百分比、括号等。
    适用于：利润计算、转化率计算、ROI 计算等场景。
    
    示例：
    - 利润 = 售价 - 成本：100 - 65
    - 利润率 = (售价-成本)/售价*100：(100-65)/100*100
    - 转化率：订单数/访客数*100
    """
    try:
        # 安全检查：只允许数字和基本运算符
        allowed_pattern = r'^[\d\s\+\-\*\/\.\(\)\%]+$'
        if not re.match(allowed_pattern, expression):
            return "表达式包含不允许的字符，只支持数字和 + - * / ( ) % 运算符"
        
        # 处理百分比
        expr = expression.replace("%", "/100")
        
        # 使用 eval 计算（已做安全检查）
        result = eval(expr)
        
        # 格式化输出
        if isinstance(result, float):
            if result == int(result):
                result = int(result)
            else:
                result = round(result, 4)
        
        return f"计算结果: {expression} = {result}"
    
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except SyntaxError:
        return "错误：表达式语法错误"
    except Exception as e:
        logger.error(f"计算失败: {e}")
        return f"计算失败：{str(e)}"


# ========== 工具列表 ==========

def get_all_tools():
    """
    获取所有可用工具列表
    用于创建 Agent 时绑定工具
    """
    return [
        knowledge_base_query,
        web_scraper,
        database_query,
        calculator,
    ]


# ========== 工具描述（供 Agent 理解）==========

TOOLS_DESCRIPTION = """
你可以使用以下工具来回答用户问题：

1. **knowledge_base_query** - 知识库查询
   - 用途：查询电商运营知识库，获取平台规则、运营策略等
   - 适用：平台政策、活动规则、运营技巧、违规条例

2. **web_scraper** - 网页抓取
   - 用途：抓取网页内容，获取实时信息
   - 适用：最新公告、实时规则、行业资讯

3. **database_query** - 数据查询
   - 用途：查询店铺运营数据
   - 适用：销售数据、库存状况、订单统计

4. **calculator** - 计算器
   - 用途：数学计算
   - 适用：利润计算、转化率、ROI 等

根据用户问题，选择合适的工具。如果需要多个信息来源，可以调用多个工具。
"""

