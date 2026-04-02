"""
无答案处理模块
- 检索置信度判断（方案 A）
- LLM 响应解析（方案 B）
- 友好提示生成
"""

import logging
import re
from typing import List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class AnswerConfidence(Enum):
    """答案置信度等级"""
    HIGH = "high"           # 高置信度，可以回答
    MEDIUM = "medium"       # 中置信度，可能部分回答
    LOW = "low"             # 低置信度，勉强回答
    NO_ANSWER = "no_answer" # 无法回答


@dataclass
class NoAnswerResult:
    """无答案检测结果"""
    is_no_answer: bool
    confidence: AnswerConfidence
    original_response: str
    friendly_response: str
    suggestions: List[str]


# ========== 检索置信度阈值 ==========
RETRIEVAL_THRESHOLD_HIGH = 0.7      # 高置信度阈值
RETRIEVAL_THRESHOLD_LOW = 0.3       # 低置信度阈值（低于此直接判定无答案）
MIN_DOCS_REQUIRED = 1               # 最少需要的文档数


# ========== 无答案标记 ==========
NO_ANSWER_MARKERS = [
    "[NO_ANSWER]",
    "[无法回答]",
    "抱歉，根据知识库内容无法回答",
    "知识库中没有找到相关信息",
    "我无法根据现有知识回答这个问题",
    "知识库中暂无相关内容",
]


# ========== 引导建议模板 ==========
SUGGESTION_TEMPLATES = {
    "rephrase": "尝试用不同的方式描述您的问题",
    "specific": "请提供更具体的问题细节",
    "category": "您可以尝试问以下类型的问题：",
    "contact": "如需更多帮助，建议咨询平台客服",
}

# 推荐问题示例（按领域）
RECOMMENDED_QUESTIONS = {
    "rule": [
        "拼多多有哪些常见违规行为？",
        "如何避免虚假发货处罚？",
        "店铺被限流了怎么办？",
    ],
    "methodology": [
        "新店如何选品？",
        "如何提升店铺转化率？",
        "直通车怎么开才有效？",
    ],
    "practice": [
        "爆款打造的步骤是什么？",
        "如何处理差评？",
        "旺季备货要注意什么？",
    ],
    "analysis": [
        "目前什么品类比较好做？",
        "竞品分析怎么做？",
        "如何判断市场容量？",
    ],
}


def check_retrieval_confidence(
    docs: List,
    scores: Optional[List[float]] = None
) -> Tuple[AnswerConfidence, str]:
    """
    检查检索结果的置信度（方案 A）
    
    Args:
        docs: 检索到的文档列表
        scores: 文档相似度分数列表（可选）
    
    Returns:
        (置信度等级, 说明信息)
    """
    # 无文档
    if not docs or len(docs) == 0:
        return AnswerConfidence.NO_ANSWER, "未检索到任何相关文档"
    
    # 如果有分数信息
    if scores and len(scores) > 0:
        max_score = max(scores)
        avg_score = sum(scores) / len(scores)
        
        if max_score < RETRIEVAL_THRESHOLD_LOW:
            return AnswerConfidence.NO_ANSWER, f"最高相似度 {max_score:.2f} 低于阈值"
        elif max_score < RETRIEVAL_THRESHOLD_HIGH:
            return AnswerConfidence.LOW, f"相似度较低 ({max_score:.2f})"
        else:
            return AnswerConfidence.HIGH, f"相似度良好 ({max_score:.2f})"
    
    # 没有分数信息，根据文档数量判断
    if len(docs) < MIN_DOCS_REQUIRED:
        return AnswerConfidence.LOW, f"仅检索到 {len(docs)} 个文档"
    
    return AnswerConfidence.MEDIUM, f"检索到 {len(docs)} 个文档"


def detect_no_answer_in_response(response: str) -> bool:
    """
    检测 LLM 响应中是否包含无答案标记（方案 B）
    
    Args:
        response: LLM 的响应文本
    
    Returns:
        是否为无答案响应
    """
    if not response:
        return True
    
    response_lower = response.lower()
    
    for marker in NO_ANSWER_MARKERS:
        if marker.lower() in response_lower:
            return True
    
    # 额外的模式匹配
    no_answer_patterns = [
        r"抱歉.{0,10}无法.{0,10}回答",
        r"知识库.{0,10}没有.{0,10}相关",
        r"没有找到.{0,10}相关.{0,10}信息",
        r"无法.{0,10}根据.{0,10}知识库",
        r"暂无.{0,10}相关.{0,10}内容",
    ]
    
    for pattern in no_answer_patterns:
        if re.search(pattern, response):
            return True
    
    return False


def generate_friendly_no_answer(
    question: str,
    domain: Optional[str] = None,
    reason: Optional[str] = None
) -> NoAnswerResult:
    """
    生成友好的无答案响应
    
    Args:
        question: 用户原始问题
        domain: 问题领域（用于推荐相关问题）
        reason: 无答案原因
    
    Returns:
        NoAnswerResult 对象
    """
    # 基础响应
    friendly_response = "抱歉，根据当前知识库内容，我无法准确回答您的问题。"
    
    if reason:
        friendly_response += f"\n\n**原因**：{reason}"
    
    # 生成建议
    suggestions = [
        SUGGESTION_TEMPLATES["rephrase"],
        SUGGESTION_TEMPLATES["specific"],
    ]
    
    # 添加推荐问题
    if domain and domain in RECOMMENDED_QUESTIONS:
        friendly_response += "\n\n**您可以尝试问以下问题**：\n"
        for q in RECOMMENDED_QUESTIONS[domain][:3]:
            friendly_response += f"- {q}\n"
    else:
        # 通用推荐
        friendly_response += "\n\n**您可以尝试问以下问题**：\n"
        all_questions = []
        for qs in RECOMMENDED_QUESTIONS.values():
            all_questions.extend(qs[:1])
        for q in all_questions[:4]:
            friendly_response += f"- {q}\n"
    
    friendly_response += f"\n{SUGGESTION_TEMPLATES['contact']}"
    
    return NoAnswerResult(
        is_no_answer=True,
        confidence=AnswerConfidence.NO_ANSWER,
        original_response="",
        friendly_response=friendly_response,
        suggestions=suggestions
    )


def process_llm_response(
    response: str,
    question: str,
    domain: Optional[str] = None
) -> NoAnswerResult:
    """
    处理 LLM 响应，检测并处理无答案情况（方案 B）
    
    Args:
        response: LLM 的原始响应
        question: 用户原始问题
        domain: 问题领域
    
    Returns:
        NoAnswerResult 对象
    """
    is_no_answer = detect_no_answer_in_response(response)
    
    if is_no_answer:
        # 清理响应中的标记
        cleaned_response = response
        for marker in NO_ANSWER_MARKERS:
            cleaned_response = cleaned_response.replace(marker, "").strip()
        
        result = generate_friendly_no_answer(question, domain)
        result.original_response = response
        
        # 如果 LLM 已经给出了部分有用信息，保留它
        if len(cleaned_response) > 50:
            result.friendly_response = cleaned_response + "\n\n---\n\n" + result.friendly_response
        
        logger.info(f"Detected no-answer response for question: {question[:50]}...")
        return result
    
    # 正常响应
    return NoAnswerResult(
        is_no_answer=False,
        confidence=AnswerConfidence.HIGH,
        original_response=response,
        friendly_response=response,
        suggestions=[]
    )


# ========== 无答案 Prompt 指令（供 Agent 使用）==========
NO_ANSWER_INSTRUCTION = """
## 无答案处理规则

你必须**严格基于知识库检索结果**回答问题。

### 以下情况必须使用 `[NO_ANSWER]` 标记：

1. **检索结果与问题不匹配**：虽然检索到了文档，但内容与用户具体问题无关
   - 例如：用户问"亚马逊开店"，检索到的是"拼多多开店"的内容
   - 这种情况下，不能用拼多多的内容回答亚马逊的问题

2. **知识库没有相关内容**：检索不到任何相关文档

3. **完全无关的领域**：问题与知识库的领域完全不相关

### 判断标准

回答前请自问：**"检索到的内容是否真的能回答用户的具体问题？"**
- 如果能 → 正常回答
- 如果不能 → 使用 `[NO_ANSWER]`

### 处理方式

1. 在回复**开头**添加 `[NO_ANSWER]` 标记
2. 诚实说明知识库中暂无相关内容
3. 建议用户咨询其他渠道或换个问法

### 示例

用户问："如何在亚马逊开店？"
检索结果：返回了"拼多多开店流程"的文档（内容不匹配）

正确回复：
```
[NO_ANSWER] 抱歉，知识库中暂无亚马逊开店的相关内容。

如需亚马逊开店信息，建议咨询亚马逊官方或专业服务商。
```

**切记**：
- 不要用"类似"的内容强行回答不匹配的问题
- 不要基于你自己的知识回答知识库之外的问题
- 宁可承认"不知道"，也不要给出不准确的答案
"""

