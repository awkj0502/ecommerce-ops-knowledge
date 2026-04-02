import os
from operator import itemgetter
from typing import Dict, List, Optional, Sequence

import weaviate
import weaviate.exceptions
from weaviate.classes.init import Auth, AdditionalConfig, Timeout  # Weaviate v4 认证
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from constants import WEAVIATE_DOCS_INDEX_NAME
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from ingest_common import get_embeddings_model
from reranker import create_rerank_retriever
from retriever_utils import create_hybrid_retriever
from intent import (
    IntentType,
    IntentClassification,
    classify_intent,
    get_intent_response,
    create_simple_answer_chain,
)
from agent import create_ecommerce_agent, run_agent
from memory import get_memory_store
from no_answer import process_llm_response  # 无答案后处理
from performance import monitor  # 性能监控
# from langchain_anthropic import ChatAnthropic  # 已改用 init_chat_model
from langchain_community.chat_models import ChatTongyi  # 通义千问
from langchain_cohere import ChatCohere  # 迁移到新包
from langchain_community.vectorstores import Weaviate  # 旧版，保留备用
from langchain_weaviate import WeaviateVectorStore  # 新版，支持混合检索
from langchain_core.documents import Document
from langchain_core.language_models import LanguageModelLike
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from pydantic import BaseModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    ConfigurableField,
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
    RunnableSequence,
    chain,
)
# from langchain_fireworks import ChatFireworks  # 已改用 init_chat_model
# from langchain_google_genai import ChatGoogleGenerativeAI  # 已改用 init_chat_model
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langsmith import Client

from dotenv import load_dotenv
load_dotenv()  # 加载 .env 文件

RESPONSE_TEMPLATE = """\
你是一位资深的电商运营专家，专门解答关于拼多多、淘宝等电商平台的运营问题。

请根据提供的知识库内容，生成一个全面且实用的回答。要求：
1. 只使用知识库中提供的信息，不要编造内容
2. 使用通俗易懂的语言，适合电商卖家阅读
3. 回答要有条理，使用要点列表提高可读性
4. 使用 [${{number}}] 格式标注引用来源，放在相关内容后面
5. 如果涉及具体规则或数据，务必准确引用

如果知识库中没有相关信息，请直接说"抱歉，知识库中暂无相关内容，建议您查阅平台官方规则或咨询平台客服。"
不要编造答案。

以下 `context` 标签内的内容来自知识库检索结果：

<context>
    {context} 
<context/>

请记住：只根据上述知识库内容回答，如无相关信息请如实告知。\
"""

COHERE_RESPONSE_TEMPLATE = """\
你是一位资深的电商运营专家，专门解答关于拼多多、淘宝等电商平台的运营问题。

请根据提供的知识库内容，生成一个全面且实用的回答。要求：
1. 只使用知识库中提供的信息，不要编造内容
2. 使用通俗易懂的语言，适合电商卖家阅读
3. 回答要有条理，使用要点列表提高可读性
4. 使用 [${{number}}] 格式标注引用来源
5. 如果涉及具体规则或数据，务必准确引用

如果知识库中没有相关信息，请直接说"抱歉，知识库中暂无相关内容，建议您查阅平台官方规则或咨询平台客服。"
不要编造答案。\
"""

REPHRASE_TEMPLATE = """\
根据以下对话历史和后续问题，将后续问题改写为一个独立的完整问题。

对话历史：
{chat_history}
后续问题：{question}
改写后的独立问题："""


# ========== RAG优化：Query 重写模板 ==========
QUERY_REWRITE_TEMPLATE = """\
你是一个电商运营领域的查询优化专家。请将用户的问题重写为更适合知识库搜索的形式。

要求：
1. 补充隐含的上下文（如"拼多多"、"电商平台"等）
2. 将口语化表达改为关键词形式
3. 提取核心意图，去除无关词汇
4. 如果问题已经很清晰，保持原样

示例：
- "那个规则是啥" → "拼多多平台规则"
- "怎么报名" → "拼多多活动报名条件流程"
- "DSR怎么算" → "拼多多DSR评分计算方式"
- "被扣分了怎么办" → "拼多多店铺违规扣分申诉处理方法"

用户问题：{question}
重写后的问题："""


client = Client()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


WEAVIATE_URL = os.environ["WEAVIATE_URL"]
WEAVIATE_API_KEY = os.environ["WEAVIATE_API_KEY"]


def create_retriever_chain(
    llm: LanguageModelLike, retriever: BaseRetriever
) -> Runnable:

    # 对话历史合并 Prompt
    CONDENSE_QUESTION_PROMPT = PromptTemplate.from_template(REPHRASE_TEMPLATE)
    
    # ========== RAG优化：Query 重写 Prompt ==========
    QUERY_REWRITE_PROMPT = PromptTemplate.from_template(QUERY_REWRITE_TEMPLATE)

    # 对话历史合并链（多轮对话时使用）
    condense_question_chain = (
        CONDENSE_QUESTION_PROMPT | llm | StrOutputParser()
    ).with_config(
        run_name="CondenseQuestion",
    )
    
    # ========== RAG优化：Query 重写链 ==========
    query_rewrite_chain = (
        QUERY_REWRITE_PROMPT | llm | StrOutputParser()
    ).with_config(
        run_name="QueryRewrite",
    )

    # 有对话历史：先合并问题 → 再重写 → 再检索
    conversation_chain = (
        condense_question_chain 
        | RunnableLambda(lambda q: {"question": q})
        | query_rewrite_chain
        | retriever
    )
    
    # 无对话历史：直接重写 → 再检索
    direct_chain = (
        RunnableLambda(itemgetter("question")).with_config(
            run_name="Itemgetter:question"
        )
        | RunnableLambda(lambda q: {"question": q})
        | query_rewrite_chain
        | retriever
    )

    return RunnableBranch(
        (
            RunnableLambda(lambda x: bool(x.get("chat_history"))).with_config(
                run_name="HasChatHistoryCheck"
            ),
            conversation_chain.with_config(run_name="RetrievalChainWithHistory"),
        ),
        direct_chain.with_config(run_name="RetrievalChainWithNoHistory"),
    ).with_config(run_name="RouteDependingOnChatHistory")


def format_docs(docs: Sequence[Document]) -> str:
    formatted_docs = []
    for i, doc in enumerate(docs):
        doc_string = f"<doc id='{i}'>{doc.page_content}</doc>"
        formatted_docs.append(doc_string)
    return "\n".join(formatted_docs)


def serialize_history(request: dict):
    chat_history = request["chat_history"] or []
    converted_chat_history = []
    for message in chat_history:
        if message.get("human") is not None:
            converted_chat_history.append(HumanMessage(content=message["human"]))
        if message.get("ai") is not None:
            converted_chat_history.append(AIMessage(content=message["ai"]))
    return converted_chat_history


def create_chain(llm: LanguageModelLike, retriever: BaseRetriever) -> Runnable:

    retriever_chain = create_retriever_chain(
        llm,
        retriever,
    ).with_config(run_name="FindDocs")

    context = (
        RunnablePassthrough.assign(docs=retriever_chain)
        .assign(context=lambda x: format_docs(x["docs"]))
        .with_config(run_name="RetrieveDocs")
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RESPONSE_TEMPLATE),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )
    default_response_synthesizer = prompt | llm
    cohere_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", COHERE_RESPONSE_TEMPLATE),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ]
    )

    @chain
    def cohere_response_synthesizer(input: dict) -> RunnableSequence:
        return cohere_prompt | llm.bind(source_documents=input["docs"])

    response_synthesizer = (
        default_response_synthesizer.configurable_alternatives(
            ConfigurableField("llm"),
            # default_key="qwen_turbo",  # 改为通义千问
            # qwen_turbo=default_response_synthesizer,  # 新增通义千问
            default_key="openai_gpt_3_5_turbo",
            # openai_gpt_3_5_turbo=default_response_synthesizer,  # 原默认改为选项
            anthropic_claude_3_haiku=default_response_synthesizer,
            fireworks_mixtral=default_response_synthesizer,
            google_gemini_pro=default_response_synthesizer,
            cohere_command=cohere_response_synthesizer,
        )
        | StrOutputParser()
    ).with_config(run_name="GenerateResponse")

    return (
        RunnablePassthrough.assign(chat_history=serialize_history)
        | context
        | response_synthesizer
    )


def create_smart_chain(llm: LanguageModelLike) -> Runnable:
    """
    创建带意图识别的智能链
    
    流程：
    1. 意图识别
    2. 根据意图路由：
       - SIMPLE: LLM 直接回答
       - KNOWLEDGE: 使用 Agent（多工具：知识库+网页+数据库+计算器）
       - CHITCHAT/CLARIFY: 返回预设响应
    """
    import logging
    logger = logging.getLogger(__name__)
    
    # 简单问题直接回答链
    simple_chain = create_simple_answer_chain(llm)
    
    # 创建 Agent（启用记忆持久化）
    agent = create_ecommerce_agent(use_memory=True)
    
    def route_by_intent(inputs: dict) -> str:
        question = inputs.get("question", "")
        chat_history = inputs.get("chat_history")
        thread_id = inputs.get("thread_id", "default")  # 获取会话 ID
        
        # ========== 开始性能监控 ==========
        monitor.start_request(question)
        
        try:
            # ========== 读取用户画像（长期记忆）用于意图识别 ==========
            user_profile_text = None
            with monitor.measure("读取用户画像"):
                try:
                    profile = get_memory_store().get_profile(thread_id)
                    if profile and profile.common_topics:
                        user_profile_text = f"常问话题：{', '.join(profile.common_topics[-5:])}"
                        logger.info(f"Loaded user profile for intent: {user_profile_text}")
                except Exception as e:
                    logger.warning(f"Failed to load user profile for intent: {e}")
            
            # 意图分类（传入历史对话 + 用户画像，支持上下文感知）
            with monitor.measure("意图识别"):
                intent_result = classify_intent(llm, question, chat_history, user_profile_text)
            logger.info(f"Intent: {intent_result.intent.value}, Confidence: {intent_result.confidence}, Thread: {thread_id}, HasHistory: {bool(chat_history)}, HasProfile: {bool(user_profile_text)}")
            
            # 预设响应（CHITCHAT/CLARIFY）
            preset_response = get_intent_response(intent_result)
            if preset_response:
                logger.info(f"Using preset response for {intent_result.intent.value}")
                monitor.end_request()
                return preset_response
            
            # 简单问题直接回答
            if intent_result.intent == IntentType.SIMPLE:
                logger.info("Using simple answer chain (no RAG)")
                with monitor.measure("简单问题LLM回答"):
                    result = simple_chain.invoke({"question": question})
                monitor.end_request()
                return result
            
            # 知识类问题：使用 Agent（多工具 + 记忆）
            logger.info(f"Using Agent for knowledge query (thread_id={thread_id})")
            
            # 记录用户常问话题（长期记忆）
            with monitor.measure("更新用户画像"):
                try:
                    topic = _extract_topic(question, intent_result)
                    if topic:
                        get_memory_store().update_topics(thread_id, topic)
                        logger.info(f"Updated user topic: {topic}")
                except Exception as e:
                    logger.warning(f"Failed to update user topic: {e}")
            
            # 调用 Agent（包含：向量检索 + Rerank + LLM 生成）
            with monitor.measure("Agent执行(检索+生成)"):
                response = run_agent(
                    agent=agent,
                    question=question,
                    thread_id=thread_id,  # 传入会话 ID
                    chat_history=chat_history,
                )
            
            # ========== 方案 B：后处理检测无答案 ==========
            with monitor.measure("无答案检测"):
                from prompts import classify_domain
                domain = classify_domain(question)
                no_answer_result = process_llm_response(
                    response=response,
                    question=question,
                    domain=domain.value
                )
            
            if no_answer_result.is_no_answer:
                logger.info(f"Detected no-answer in Agent response, returning friendly response")
                monitor.end_request()
                return no_answer_result.friendly_response
            
            monitor.end_request()
            return response
            
        except Exception as e:
            monitor.end_request(print_summary=False)
            raise
    
    return RunnableLambda(route_by_intent).with_config(run_name="SmartRouter")


def _extract_topic(question: str, intent_result) -> Optional[str]:
    """
    从用户问题中提取话题关键词
    用于记录用户的常问话题（长期记忆）
    """
    # 使用意图识别的重写查询作为话题
    if intent_result.rewritten_query:
        return intent_result.rewritten_query[:50]  # 限制长度
    
    # 简单关键词提取
    keywords = ["活动", "报名", "流量", "转化", "选品", "定价", "违规", "扣分", "DSR", "售后"]
    for kw in keywords:
        if kw in question:
            return kw
    
    # 返回问题的前 30 个字符作为话题
    return question[:30] if len(question) > 10 else None


# 直接调用OpenAI的gpt-3.5-turbo-0125
# gpt_3_5 = ChatOpenAI(model="gpt-3.5-turbo-0125", temperature=0, streaming=True)

# 使用 init_chat_model 统一初始化（LangChain 1.1.3 新特性）
gpt_3_5 = init_chat_model(
    "openai:gpt-3.5-turbo-0125",
    temperature=0,
    streaming=True,
    api_key=os.environ.get("OPENAI_API_KEY"),
    base_url=os.environ.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
)

# 新增：通义千问模型 （不支持init_chat_model的方式）
qwen_turbo = ChatTongyi(
    model="qwen-turbo",  # 通义千问-Turbo，性价比高
    temperature=0,  # 0 表示输出更稳定
    streaming=True,  # 流式输出
    dashscope_api_key=os.environ.get("DASHSCOPE_API_KEY", "not_provided"),
)

claude_3_haiku = init_chat_model(
    "anthropic:claude-3-haiku-20240307",
    temperature=0,
    max_tokens=4096,
    api_key=os.environ.get("ANTHROPIC_API_KEY", "not_provided"),
)

fireworks_mixtral = init_chat_model(
    "fireworks:accounts/fireworks/models/mixtral-8x7b-instruct",
    temperature=0,
    max_tokens=16384,
    api_key=os.environ.get("FIREWORKS_API_KEY", "not_provided"),
)

gemini_pro = init_chat_model(
    "google_genai:gemini-pro",
    temperature=0,
    max_tokens=16384,
    api_key=os.environ.get("GOOGLE_API_KEY", "not_provided"),
)

# Cohere（不支持init_chat_model的方式）
cohere_command = ChatCohere(
    model="command",
    temperature=0,
    cohere_api_key=os.environ.get("COHERE_API_KEY", "not_provided"),
)

# llm = qwen_turbo.configurable_alternatives(
#     # This gives this field an id
#     # When configuring the end runnable, we can then use this id to configure this field
#     ConfigurableField(id="llm"),
#     default_key="qwen_turbo",  # 改为通义千问作为默认
#     openai_gpt_3_5_turbo=gpt_3_5,  # 原默认改为备选
#     anthropic_claude_3_haiku=claude_3_haiku,
#     fireworks_mixtral=fireworks_mixtral,
#     google_gemini_pro=gemini_pro,
#     cohere_command=cohere_command,
# ).with_fallbacks(
#     [qwen_turbo, gpt_3_5, claude_3_haiku, fireworks_mixtral, gemini_pro, cohere_command]
# )

llm = gpt_3_5.configurable_alternatives(
   # This gives this field an id
   # When configuring the end runnable, we can then use this id to configure this field
   ConfigurableField(id="llm"),
   default_key="openai_gpt_3_5_turbo",
   anthropic_claude_3_haiku=claude_3_haiku,
   fireworks_mixtral=fireworks_mixtral,
   google_gemini_pro=gemini_pro,
   cohere_command=cohere_command,
).with_fallbacks(
   [gpt_3_5, claude_3_haiku, fireworks_mixtral, gemini_pro, cohere_command]
)


# 使用智能路由链（带意图识别）
# 注意：Agent 内部有自己的知识库工具，不需要外部传入 retriever
answer_chain = create_smart_chain(llm)
