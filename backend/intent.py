"""
意图识别模块
使用 LLM 对用户问题进行意图分类，实现智能路由
支持结合历史对话进行上下文感知的意图识别
"""
import logging
from enum import Enum
from typing import Optional, List, Dict

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class IntentType(str, Enum):
    """意图类型枚举"""
    SIMPLE = "simple"           # 简单问题，LLM 直接回答
    KNOWLEDGE = "knowledge"     # 需要查知识库
    CHITCHAT = "chitchat"       # 闲聊/无关问题
    CLARIFY = "clarify"         # 需要澄清


class IntentClassification(BaseModel):
    """意图分类结果"""
    intent: IntentType = Field(description="识别出的意图类型")
    confidence: float = Field(description="置信度，0-1之间", ge=0, le=1)
    reasoning: str = Field(description="分类理由，简短说明")
    rewritten_query: Optional[str] = Field(
        default=None, 
        description="如果是 KNOWLEDGE 类型，重写后更适合检索的查询"
    )


INTENT_CLASSIFICATION_PROMPT = """\
你是一个电商运营知识库的意图识别专家。请分析用户的问题，判断其意图类型。

## 用户画像（长期记忆）
{user_profile}

## 历史对话（用于理解上下文）
{chat_history}

## 当前用户问题
{question}

## 意图类型说明

1. **simple** - 简单问题，你可以直接回答，不需要查询知识库
   - 例如：通用知识问题、简单计算、概念解释
   - 如："什么是 GMV"、"ROI 怎么计算"、"1+1等于几"

2. **knowledge** - 电商运营相关问题，需要查询知识库获取专业信息
   - 例如：平台规则、运营策略、活动玩法、选品方法
   - 如："拼多多百亿补贴怎么报名"、"店铺流量下降怎么办"、"如何提高转化率"
   - 注意：如果结合历史对话能理解用户意图，也应判断为 knowledge

3. **chitchat** - 闲聊或与电商运营完全无关的问题
   - 例如：天气、娱乐、个人问题
   - 如："今天天气怎么样"、"你叫什么名字"

4. **clarify** - 问题不清晰，需要用户补充信息
   - 例如：问题太模糊、缺少关键信息，且无法从历史对话中推断
   - 如："怎么弄"、"帮我看看"（在没有上下文时）
   - 注意：如果历史对话中有上下文，应尝试理解用户意图，而不是要求澄清

## 判断原则
- 优先结合用户画像和历史对话理解用户意图
- 如果历史对话中有相关上下文，应判断为 knowledge
- 只有在完全无法理解用户意图时，才判断为 clarify

## 🔥 用户画像使用说明（重要！）
当用户画像中显示"常问话题"时，如果用户提出模糊问题，必须结合常问话题来理解：

**示例 1：**
- 用户画像：常问话题是"活动、百亿补贴、双十一"
- 用户问："有什么推荐的？"
- 正确理解："有什么活动推荐？" → 判断为 **knowledge**
- 错误理解：当作无意义闲聊 → chitchat ❌

**示例 2：**
- 用户画像：常问话题是"选品、定价"
- 用户问："怎么弄？"
- 正确理解："选品/定价怎么弄？" → 判断为 **knowledge**
- 错误理解：要求澄清 → clarify ❌

**关键规则：用户画像 + 模糊问题 = knowledge（而非 chitchat 或 clarify）**

## 输出要求
{format_instructions}
"""


def format_chat_history(chat_history: List[Dict[str, str]]) -> str:
    """
    格式化历史对话为文本
    
    Args:
        chat_history: 历史对话列表，格式为 [{"human": "...", "ai": "..."}, ...]
        
    Returns:
        格式化的历史对话文本
    """
    if not chat_history:
        return "无历史对话"
    
    formatted = []
    for i, turn in enumerate(chat_history[-5:], 1):  # 只取最近 5 轮
        if turn.get("human"):
            formatted.append(f"用户: {turn['human']}")
        if turn.get("ai"):
            formatted.append(f"助手: {turn['ai'][:200]}...")  # 截断过长的回复
    
    return "\n".join(formatted) if formatted else "无历史对话"


def create_intent_classifier(llm):
    """
    创建意图分类器
    
    Args:
        llm: 语言模型实例
        
    Returns:
        意图分类链
    """
    parser = PydanticOutputParser(pydantic_object=IntentClassification)
    
    prompt = ChatPromptTemplate.from_template(INTENT_CLASSIFICATION_PROMPT)
    
    chain = prompt.partial(
        format_instructions=parser.get_format_instructions()
    ) | llm | parser
    
    return chain


def classify_intent(
    llm, 
    question: str, 
    chat_history: List[Dict[str, str]] = None,
    user_profile: str = None
) -> IntentClassification:
    """
    对用户问题进行意图分类（支持上下文感知 + 用户画像）
    
    Args:
        llm: 语言模型实例
        question: 用户问题
        chat_history: 历史对话（可选），用于上下文理解
        user_profile: 用户画像文本（可选），用于长期记忆
        
    Returns:
        IntentClassification 分类结果
    """
    classifier = create_intent_classifier(llm)
    
    # 格式化历史对话
    history_text = format_chat_history(chat_history)
    
    # 用户画像
    profile_text = user_profile if user_profile else "无用户画像"
    
    try:
        result = classifier.invoke({
            "question": question,
            "chat_history": history_text,
            "user_profile": profile_text
        })
        logger.info(f"Intent classification: {result.intent.value} (confidence: {result.confidence}, has_history: {bool(chat_history)}, has_profile: {bool(user_profile)})")
        return result
    except Exception as e:
        logger.warning(f"Intent classification failed: {e}, defaulting to KNOWLEDGE")
        # 分类失败时默认走知识库查询
        return IntentClassification(
            intent=IntentType.KNOWLEDGE,
            confidence=0.5,
            reasoning="分类失败，默认查询知识库",
            rewritten_query=question
        )


def get_intent_response(intent: IntentClassification) -> Optional[str]:
    """
    根据意图类型返回预设响应（用于 CHITCHAT 和 CLARIFY）
    
    Args:
        intent: 意图分类结果
        
    Returns:
        预设响应文本，如果不需要预设响应则返回 None
    """
    if intent.intent == IntentType.CHITCHAT:
        return "我是电商运营知识助手，专注于解答拼多多等电商平台的运营问题。请问有什么电商运营相关的问题我可以帮您解答吗？"
    
    if intent.intent == IntentType.CLARIFY:
        return "您的问题不太清晰，能否补充一些细节？比如：\n- 您使用的是哪个电商平台？\n- 遇到了什么具体问题？\n- 希望达成什么目标？"
    
    return None


# ========== 简单问题直接回答的 Prompt ==========
SIMPLE_ANSWER_PROMPT = """\
你是一个电商运营专家助手。请直接回答用户的问题。

用户问题：{question}

请简洁、准确地回答。
"""


def create_simple_answer_chain(llm):
    """
    创建简单问题直接回答链
    
    Args:
        llm: 语言模型实例
        
    Returns:
        简单回答链
    """
    from langchain_core.output_parsers import StrOutputParser
    
    prompt = ChatPromptTemplate.from_template(SIMPLE_ANSWER_PROMPT)
    chain = prompt | llm | StrOutputParser()
    
    return chain

