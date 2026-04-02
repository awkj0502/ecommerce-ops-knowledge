"""Main entrypoint for the app."""
import asyncio
import os
import logging
from datetime import datetime
from typing import Dict, List, Optional, Union
from uuid import UUID
from contextlib import asynccontextmanager

import langsmith
from chain import answer_chain
from agent import get_agent, run_agent, run_agent_stream
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import json
# from langserve import add_routes  # 已删除，改用自定义 SSE 接口
from langsmith import Client
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========== 统一请求模型定义 ==========

class IntentAgentRequest(BaseModel):
    """智能路由接口请求模型（意图识别 + Agent）
    
    用于 /intent_agent/* 接口
    特点：先意图识别，再路由到不同处理方式
    """
    question: str
    chat_history: Optional[List[Dict[str, str]]] = None
    thread_id: str = "default"  # 会话 ID，用于记忆持久化


class RagRequest(BaseModel):
    """基础 RAG 接口请求模型（v1 老式 RAG 链）
    
    用于 /rag/chat 接口
    特点：直接检索 + 生成，简单高效
    """
    question: str
    thread_id: str = "default"
    chat_history: Optional[List[Dict[str, str]]] = None


class AgentRequest(BaseModel):
    """Agent 接口请求模型（多工具调用）
    
    用于 /agent/chat 接口
    特点：支持多工具智能选择（知识库/网页/数据库/计算器）
    """
    question: str
    thread_id: str = "default"
    chat_history: Optional[List[Dict[str, str]]] = None

# 创建langsmith客户端
client = Client()


# ========== 应用生命周期管理 ==========
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理
    - 启动时：初始化调度器、预加载模型
    - 关闭时：停止调度器
    """
    import time
    
    # 启动时执行
    logger.info("Starting application...")
    startup_start = time.time()
    
    # ========== 预加载模型和连接（提升首次请求速度）==========
    logger.info("=" * 60)
    logger.info("🚀 预加载模型和连接...")
    
    # 1. 预加载 Embedding 模型
    try:
        logger.info("📦 Loading Embedding model...")
        embed_start = time.time()
        from ingest_common import get_embeddings_model
        get_embeddings_model()
        logger.info(f"✅ Embedding model loaded ({time.time() - embed_start:.2f}s)")
    except Exception as e:
        logger.warning(f"⚠️ Failed to preload Embedding model: {e}")
    
    # 2. 预加载 Reranker 模型
    try:
        logger.info("📦 Loading Reranker model...")
        rerank_start = time.time()
        from reranker import get_reranker
        get_reranker()
        logger.info(f"✅ Reranker model loaded ({time.time() - rerank_start:.2f}s)")
    except Exception as e:
        logger.warning(f"⚠️ Failed to preload Reranker model: {e}")
    
    # 3. 预加载 VectorStore 连接
    try:
        logger.info("📦 Connecting to VectorStore...")
        vs_start = time.time()
        from retriever_qdrant import _get_cached_vectorstore
        _get_cached_vectorstore()
        logger.info(f"✅ VectorStore connected ({time.time() - vs_start:.2f}s)")
    except Exception as e:
        logger.warning(f"⚠️ Failed to preload VectorStore: {e}")
    
    # 4. 预加载 Agent（可选，较慢但能提升首次 Agent 请求速度）
    try:
        logger.info("📦 Initializing Agent...")
        agent_start = time.time()
        from agent import get_agent
        get_agent()
        logger.info(f"✅ Agent initialized ({time.time() - agent_start:.2f}s)")
    except Exception as e:
        logger.warning(f"⚠️ Failed to preload Agent: {e}")
    
    logger.info(f"🎉 预加载完成！总耗时: {time.time() - startup_start:.2f}s")
    logger.info("=" * 60)
    
    # 初始化规则更新调度器（可选，通过环境变量控制）
    enable_scheduler = os.environ.get("ENABLE_RULE_SCHEDULER", "false").lower() == "true"
    if enable_scheduler:
        try:
            from scheduler import start_scheduler
            update_hour = int(os.environ.get("RULE_UPDATE_HOUR", "2"))
            update_minute = int(os.environ.get("RULE_UPDATE_MINUTE", "0"))
            start_scheduler(
                update_hour=update_hour,
                update_minute=update_minute,
                enable_daily=True,
                enable_startup=False,
            )
            logger.info(f"Rule update scheduler started (daily at {update_hour:02d}:{update_minute:02d})")
        except Exception as e:
            logger.warning(f"Failed to start scheduler: {e}")
    else:
        logger.info("Rule scheduler disabled (set ENABLE_RULE_SCHEDULER=true to enable)")
    
    yield  # 应用运行中
    
    # 关闭时执行
    logger.info("Shutting down application...")
    try:
        from scheduler import stop_scheduler
        stop_scheduler()
    except Exception as e:
        logger.warning(f"Error stopping scheduler: {e}")


# 创建 FastAPI 应用（使用 lifespan）
app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# 注意：已删除 LangServe 的 add_routes，改用自定义 SSE 流式接口
# 原 LangServe 路由：/intent_agent/invoke, /intent_agent/stream
# 新自定义路由：/intent_agent/chat, /intent_agent/chat/stream


# ========== 基础 RAG 接口（v1 老式 RAG 链）==========
@app.post("/rag/chat")
async def rag_chat(request: RagRequest):
    """
    基础 RAG 接口 - 传统检索增强生成（v1 版本）
    
    技术链路：
    1. Query 重写（将口语化问题改为关键词形式）
    2. 向量检索 + Rerank（混合检索 + 重排序）
    3. LLM 生成回答（基于检索内容生成）
    
    特点：
    - 简单直接，没有意图识别
    - 没有 Agent 工具调用
    - 适合单纯的知识库问答场景
    
    与 v2/v3 的区别：
    - v2 Agent: 支持多工具调用（知识库/网页/数据库/计算器）
    - v3 智能路由: 先意图识别，再选择处理方式
    """
    from chain import create_chain, llm
    from retriever_utils import get_retriever
    from prompts import classify_domain
    from performance import monitor
    
    try:
        # 开始性能监控
        monitor.start_request(request.question)
        
        # 1. 领域分类（用于检索过滤）
        with monitor.measure("领域分类"):
            category = classify_domain(request.question)
        
        # 2. 获取检索器（带 Rerank）
        with monitor.measure("初始化Retriever"):
            retriever = get_retriever(use_rerank=True, top_n=5, category=category)
        
        # 3. 创建老式 RAG 链
        rag_chain = create_chain(llm, retriever)
        
        # 4. 执行 RAG 链
        with monitor.measure("RAG链执行(检索+生成)"):
            response = rag_chain.invoke({
                "question": request.question,
                "chat_history": request.chat_history or [],
            })
        
        monitor.end_request()
        return {"response": response, "code": 200}
        
    except Exception as e:
        monitor.end_request(print_summary=False)
        logger.error(f"RAG chat error: {e}")
        return {"response": f"系统错误: {str(e)}", "code": 500}


# ========== Agent 接口（多数据源查询）==========
@app.post("/agent/chat")
async def agent_chat(request: AgentRequest):
    """
    Agent 接口 - 支持多数据源查询
    
    与普通 RAG 的区别：
    - 自动选择合适的工具（知识库、网页、数据库、计算器）
    - 支持复杂问题分解
    - 多步推理
    """
    agent = get_agent()
    response = run_agent(
        agent=agent,
        question=request.question,
        thread_id=request.thread_id,
        chat_history=request.chat_history,
    )
    return {"response": response, "code": 200}


# ========== 基础 RAG 流式接口（v1）==========
@app.post("/rag/chat/stream")
async def rag_chat_stream(request: RagRequest):
    """
    基础 RAG 流式接口 - 使用 SSE 实时输出
    
    解决问题：
    - 避免前端超时（非流式需要等待全部处理完成）
    - 用户可以看到生成过程，体验更好
    
    技术实现：
    - 使用 Server-Sent Events (SSE)
    - LangChain chain.astream() 异步流式输出
    """
    from chain import create_chain, llm
    from retriever_utils import get_retriever
    from prompts import classify_domain
    
    async def generate():
        try:
            # 1. 发送状态：开始处理
            yield f"data: {json.dumps({'type': 'status', 'content': '正在分析问题...'}, ensure_ascii=False)}\n\n"
            
            # 2. 领域分类
            category = classify_domain(request.question)
            yield f"data: {json.dumps({'type': 'status', 'content': '正在检索知识库...'}, ensure_ascii=False)}\n\n"
            
            # 3. 获取检索器（带 Rerank）
            retriever = get_retriever(use_rerank=True, top_n=5, category=category)
            
            # 4. 创建 RAG 链
            rag_chain = create_chain(llm, retriever)
            
            yield f"data: {json.dumps({'type': 'status', 'content': '正在生成回答...'}, ensure_ascii=False)}\n\n"
            
            # 5. 流式执行 RAG 链
            async for chunk in rag_chain.astream({
                "question": request.question,
                "chat_history": request.chat_history or [],
            }):
                if chunk:
                    yield f"data: {json.dumps({'type': 'token', 'content': chunk}, ensure_ascii=False)}\n\n"
            
            # 6. 发送结束标记
            yield f"data: {json.dumps({'type': 'end', 'content': ''}, ensure_ascii=False)}\n\n"
            
        except Exception as e:
            logger.error(f"RAG stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        }
    )


# ========== 智能路由非流式接口（v3）==========
@app.post("/intent_agent/chat")
async def intent_agent_chat(request: IntentAgentRequest):
    """
    智能路由接口 - 非流式版本（用于测试/评估）
    
    流程：
    1. 读取用户画像（长期记忆）
    2. 意图识别
    3. 根据意图路由处理
    4. 无答案检测
    """
    from performance import monitor
    
    try:
        monitor.start_request(request.question)
        
        # 调用智能路由链（answer_chain 已在模块顶部导入）
        response = answer_chain.invoke({
            "question": request.question,
            "chat_history": request.chat_history or [],
            "thread_id": request.thread_id,
        })
        
        monitor.end_request()
        return {"response": response, "code": 200}
        
    except Exception as e:
        monitor.end_request(print_summary=False)
        logger.error(f"Intent agent chat error: {e}")
        return {"response": f"系统错误: {str(e)}", "code": 500}


# ========== 智能路由流式接口（v3）==========
@app.post("/intent_agent/chat/stream")
async def intent_agent_chat_stream(request: IntentAgentRequest):
    """
    智能路由流式接口 - 使用 SSE 实时输出
    
    流程：
    1. 读取用户画像（长期记忆）
    2. 意图识别
    3. 根据意图路由：
       - SIMPLE: LLM 直接回答
       - KNOWLEDGE: 使用 Agent（多工具）
       - CHITCHAT/CLARIFY: 返回预设响应
    4. 无答案检测
    
    每个步骤完成后发送状态消息，避免前端超时
    """
    from intent import classify_intent, get_intent_response, IntentType
    from agent import create_ecommerce_agent, run_agent_stream
    from memory import get_memory_store
    from no_answer import process_llm_response
    from prompts import classify_domain
    from chain import llm, create_simple_answer_chain
    
    def generate():
        try:
            question = request.question
            chat_history = request.chat_history
            thread_id = request.thread_id
            
            # 1. 读取用户画像
            yield f"data: {json.dumps({'type': 'status', 'content': '正在读取用户画像...'}, ensure_ascii=False)}\n\n"
            user_profile_text = None
            try:
                profile = get_memory_store().get_profile(thread_id)
                if profile and profile.common_topics:
                    user_profile_text = f"常问话题：{', '.join(profile.common_topics[-5:])}"
                    logger.info(f"Loaded user profile: {user_profile_text}")
            except Exception as e:
                logger.warning(f"Failed to load user profile: {e}")
            
            # 2. 意图识别
            yield f"data: {json.dumps({'type': 'status', 'content': '正在分析意图...'}, ensure_ascii=False)}\n\n"
            intent_result = classify_intent(llm, question, chat_history, user_profile_text)
            logger.info(f"Intent: {intent_result.intent.value}, Confidence: {intent_result.confidence}")
            
            # 3. 预设响应（CHITCHAT/CLARIFY）
            preset_response = get_intent_response(intent_result)
            if preset_response:
                logger.info(f"Using preset response for {intent_result.intent.value}")
                yield f"data: {json.dumps({'type': 'token', 'content': preset_response}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'end', 'content': ''}, ensure_ascii=False)}\n\n"
                return
            
            # 4. 简单问题直接回答
            if intent_result.intent == IntentType.SIMPLE:
                logger.info("Using simple answer chain (no RAG)")
                yield f"data: {json.dumps({'type': 'status', 'content': '正在生成回答...'}, ensure_ascii=False)}\n\n"
                simple_chain = create_simple_answer_chain(llm)
                # 流式输出简单回答
                for chunk in simple_chain.stream({"question": question}):
                    if chunk:
                        yield f"data: {json.dumps({'type': 'token', 'content': chunk}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'end', 'content': ''}, ensure_ascii=False)}\n\n"
                return
            
            # 5. 知识类问题：使用 Agent
            logger.info(f"Using Agent for knowledge query (thread_id={thread_id})")
            
            # 更新用户画像
            yield f"data: {json.dumps({'type': 'status', 'content': '正在更新用户画像...'}, ensure_ascii=False)}\n\n"
            try:
                # 简单话题提取
                topic = question[:30] if len(question) > 10 else None
                if topic:
                    get_memory_store().update_topics(thread_id, topic)
            except Exception as e:
                logger.warning(f"Failed to update user topic: {e}")
            
            # 6. Agent 流式执行
            yield f"data: {json.dumps({'type': 'status', 'content': '正在检索知识库并生成回答...'}, ensure_ascii=False)}\n\n"
            
            agent = create_ecommerce_agent(use_memory=True)
            accumulated_response = ""
            
            for chunk in run_agent_stream(
                agent=agent,
                question=question,
                thread_id=thread_id,
                chat_history=chat_history,
            ):
                if chunk.get("type") == "token":
                    accumulated_response += chunk.get("content", "")
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            
            # 7. 无答案检测（后处理）
            if accumulated_response:
                domain = classify_domain(question)
                no_answer_result = process_llm_response(
                    response=accumulated_response,
                    question=question,
                    domain=domain.value
                )
                
                if no_answer_result.is_no_answer:
                    logger.info("Detected no-answer, returning friendly response")
                    # 发送友好的无答案响应
                    yield f"data: {json.dumps({'type': 'no_answer', 'content': no_answer_result.friendly_response}, ensure_ascii=False)}\n\n"
            
        except Exception as e:
            logger.error(f"Intent agent stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


# ========== Agent 流式接口（v2）==========
@app.post("/agent/chat/stream")
async def agent_chat_stream(request: AgentRequest):
    """
    Agent 流式接口 - 使用 SSE 实时输出
    
    解决问题：
    - Agent 执行时间长（工具调用、多步推理）
    - 避免前端超时
    - 用户可以看到思考过程
    
    技术实现：
    - 使用 Server-Sent Events (SSE)
    - LangChain agent.stream() 流式输出
    """
    def generate():
        try:
            # 1. 发送状态：开始处理
            yield f"data: {json.dumps({'type': 'status', 'content': '正在思考...'}, ensure_ascii=False)}\n\n"
            
            # 2. 获取 Agent 单例
            agent = get_agent()
            
            # 3. 流式执行 Agent
            for chunk in run_agent_stream(
                agent=agent,
                question=request.question,
                thread_id=request.thread_id,
                chat_history=request.chat_history,
            ):
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                
        except Exception as e:
            logger.error(f"Agent stream error: {e}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


class SendFeedbackBody(BaseModel):
    run_id: UUID
    key: str = "user_score"

    score: Union[float, int, bool, None] = None
    feedback_id: Optional[UUID] = None
    comment: Optional[str] = None

# 提交反馈
@app.post("/feedback")
async def send_feedback(body: SendFeedbackBody):
    client.create_feedback(
        body.run_id,
        body.key,
        score=body.score,
        comment=body.comment,
        feedback_id=body.feedback_id,
    )
    return {"result": "posted feedback successfully", "code": 200}


class UpdateFeedbackBody(BaseModel):
    feedback_id: UUID
    score: Union[float, int, bool, None] = None
    comment: Optional[str] = None

# 更新反馈
@app.patch("/feedback")
async def update_feedback(body: UpdateFeedbackBody):
    feedback_id = body.feedback_id
    if feedback_id is None:
        return {
            "result": "No feedback ID provided",
            "code": 400,
        }
    client.update_feedback(
        feedback_id,
        score=body.score,
        comment=body.comment,
    )
    return {"result": "patched feedback successfully", "code": 200}


# TODO: Update when async API is available
async def _arun(func, *args, **kwargs):
    return await asyncio.get_running_loop().run_in_executor(None, func, *args, **kwargs)


async def aget_trace_url(run_id: str) -> str:
    for i in range(5):
        try:
            await _arun(client.read_run, run_id)
            break
        except langsmith.utils.LangSmithError:
            await asyncio.sleep(1**i)

    if await _arun(client.run_is_shared, run_id):
        return await _arun(client.read_run_shared_link, run_id)
    return await _arun(client.share_run, run_id)


class GetTraceBody(BaseModel):
    run_id: UUID

# 追踪接口
@app.post("/get_trace")
async def get_trace(body: GetTraceBody):
    run_id = body.run_id
    if run_id is None:
        return {
            "result": "No LangSmith run ID provided",
            "code": 400,
        }
    return await aget_trace_url(str(run_id))


# ========== 规则更新接口 ==========

@app.post("/rules/update")
async def trigger_rule_update(force: bool = False):
    """
    手动触发规则更新
    
    Args:
        force: 是否强制更新（忽略变更检测，全部重新索引）
    
    返回：
        更新记录
    """
    try:
        from rule_updater import RuleUpdater
        from dataclasses import asdict
        
        updater = RuleUpdater()
        record = updater.update(force=force)
        
        return {
            "code": 200,
            "message": "Update completed",
            "data": asdict(record),
        }
    except Exception as e:
        logger.error(f"Rule update failed: {e}")
        return {
            "code": 500,
            "message": f"Update failed: {str(e)}",
            "data": None,
        }


@app.get("/rules/history")
async def get_rule_update_history(limit: int = 10):
    """
    获取规则更新历史
    
    Args:
        limit: 返回的记录数量
    
    返回：
        更新记录列表
    """
    try:
        from rule_updater import RuleUpdater
        
        updater = RuleUpdater()
        history = updater.get_update_history(limit=limit)
        
        return {
            "code": 200,
            "data": history,
        }
    except Exception as e:
        logger.error(f"Failed to get update history: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": [],
        }


@app.get("/rules/scheduler/status")
async def get_scheduler_status():
    """
    获取调度器状态
    
    返回：
        - available: 调度器是否可用
        - running: 是否正在运行
        - jobs: 已注册的任务列表
    """
    try:
        from scheduler import get_scheduler_status as _get_status
        return {
            "code": 200,
            "data": _get_status(),
        }
    except Exception as e:
        logger.error(f"Failed to get scheduler status: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": None,
        }


# ========== 性能监控接口 ==========

@app.get("/performance/stats")
async def get_performance_stats():
    """
    获取性能统计信息
    
    返回：
        - total_requests: 总请求数
        - avg_total_ms: 平均响应时间
        - by_step: 各步骤的统计信息
    """
    try:
        from performance import monitor
        return {
            "code": 200,
            "data": monitor.get_stats(),
        }
    except Exception as e:
        logger.error(f"Failed to get performance stats: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": None,
        }


@app.get("/performance/history")
async def get_performance_history(limit: int = 10):
    """
    获取最近的请求性能记录
    
    Args:
        limit: 返回的记录数量
    
    返回：
        最近请求的性能详情
    """
    try:
        from performance import monitor
        return {
            "code": 200,
            "data": monitor.get_history(limit=limit),
        }
    except Exception as e:
        logger.error(f"Failed to get performance history: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": [],
        }


@app.post("/performance/report")
async def save_performance_report():
    """
    保存性能报告到文件
    """
    try:
        from performance import monitor
        monitor.save_report()
        return {
            "code": 200,
            "message": "Performance report saved",
        }
    except Exception as e:
        logger.error(f"Failed to save performance report: {e}")
        return {
            "code": 500,
            "message": str(e),
        }


# ==================== RAG 评估体系接口 ====================

from dataclasses import asdict as dataclass_asdict


async def rag_chain_for_eval(question: str):
    """
    用于评估的 RAG 链封装
    返回 (answer, contexts) 元组
    
    这个函数模拟完整的 RAG 流程：
    1. 检索相关文档
    2. 生成回答
    """
    from retriever_utils import get_retriever
    from prompts import classify_domain
    from reranker import RerankRetriever
    
    try:
        # 1. 领域分类
        category = classify_domain(question)
        
        # 2. 获取检索器
        retriever = get_retriever(use_rerank=True, top_n=5, category=category)
        
        # 3. 检索文档
        if isinstance(retriever, RerankRetriever):
            base_docs = retriever.base_retriever.invoke(question)
            docs = retriever.reranker.rerank(question, base_docs)
        else:
            docs = retriever.invoke(question)
        
        contexts = [doc.page_content for doc in docs]
        
        # 4. 生成回答（调用 Agent）
        agent = get_agent()
        answer = run_agent(
            agent=agent,
            question=question,
            thread_id=f"eval_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            chat_history=None,
        )
        
        return answer, contexts
        
    except Exception as e:
        logger.error(f"RAG chain error for evaluation: {e}")
        raise


@app.post("/evaluation/run")
async def run_evaluation(
    category: Optional[str] = None,
    difficulty: Optional[str] = None,
):
    """
    运行 RAGAS 评估
    
    Args:
        category: 可选，按类别筛选测试用例（rule/methodology/practice/analysis）
        difficulty: 可选，按难度筛选测试用例（easy/medium/hard）
    
    Returns:
        评估结果摘要和报告路径
    """
    try:
        from evaluation import RAGASEvaluator, EvaluationReporter
        
        # 初始化评估器
        evaluator = RAGASEvaluator()
        evaluator.set_rag_chain(rag_chain_for_eval)
        
        # 运行评估
        report = await evaluator.run_evaluation(
            category=category,
            difficulty=difficulty
        )
        
        # 生成 HTML 报告
        reporter = EvaluationReporter()
        html_path = reporter.generate_html_report(dataclass_asdict(report))
        
        return {
            "code": 200,
            "message": "Evaluation completed",
            "data": {
                "evaluation_id": report.evaluation_id,
                "timestamp": report.timestamp,
                "total_questions": report.total_questions,
                "successful_questions": report.successful_questions,
                "failed_questions": report.failed_questions,
                "overall_score": round(report.overall_score, 4),
                "metrics": {
                    "faithfulness": round(report.avg_faithfulness, 4),
                    "answer_relevancy": round(report.avg_answer_relevancy, 4),
                    "context_precision": round(report.avg_context_precision, 4),
                    "context_recall": round(report.avg_context_recall, 4),
                },
                "html_report": html_path,
            }
        }
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return {
            "code": 500,
            "message": f"Evaluation failed: {str(e)}",
            "data": None,
        }


@app.get("/evaluation/history")
async def get_evaluation_history(limit: int = 10):
    """
    获取历史评估记录
    
    Args:
        limit: 返回的记录数量，默认10条
    
    Returns:
        历史评估报告列表
    """
    try:
        from evaluation import RAGASEvaluator
        
        evaluator = RAGASEvaluator()
        history = evaluator.get_history(limit=limit)
        
        return {
            "code": 200,
            "data": history,
        }
    except Exception as e:
        logger.error(f"Failed to get evaluation history: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": [],
        }


@app.get("/evaluation/report/{evaluation_id}")
async def get_evaluation_report(evaluation_id: str):
    """
    获取指定的评估报告详情
    
    Args:
        evaluation_id: 评估 ID（如 20260114_153000）
    
    Returns:
        完整的评估报告数据
    """
    try:
        from evaluation import RAGASEvaluator
        
        evaluator = RAGASEvaluator()
        report = evaluator.get_report(evaluation_id)
        
        if report:
            return {
                "code": 200,
                "data": report,
            }
        else:
            return {
                "code": 404,
                "message": f"Report {evaluation_id} not found",
                "data": None,
            }
    except Exception as e:
        logger.error(f"Failed to get evaluation report: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": None,
        }


@app.get("/evaluation/compare")
async def compare_evaluations(baseline_id: str, comparison_id: str):
    """
    对比两次评估结果
    
    Args:
        baseline_id: 基准评估 ID
        comparison_id: 对比评估 ID
    
    Returns:
        各指标的变化对比
    """
    try:
        from evaluation import RAGASEvaluator
        
        evaluator = RAGASEvaluator()
        comparison = evaluator.compare_reports(baseline_id, comparison_id)
        
        return {
            "code": 200,
            "data": comparison,
        }
    except ValueError as e:
        return {
            "code": 404,
            "message": str(e),
            "data": None,
        }
    except Exception as e:
        logger.error(f"Failed to compare evaluations: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": None,
        }


@app.get("/evaluation/dataset")
async def get_evaluation_dataset():
    """
    获取评估数据集（所有测试用例）
    
    Returns:
        测试用例列表
    """
    try:
        from evaluation import EvaluationDataset
        
        dataset = EvaluationDataset()
        
        return {
            "code": 200,
            "data": {
                "total": dataset.count(),
                "test_cases": dataset.to_dict_list(),
            }
        }
    except Exception as e:
        logger.error(f"Failed to get dataset: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": None,
        }


@app.post("/evaluation/dataset/add")
async def add_test_case(
    question: str,
    ground_truth: str,
    category: Optional[str] = None,
    difficulty: Optional[str] = None
):
    """
    添加测试用例到评估数据集
    
    Args:
        question: 测试问题
        ground_truth: 标准答案
        category: 类别（rule/methodology/practice/analysis）
        difficulty: 难度（easy/medium/hard）
    
    Returns:
        添加的测试用例
    """
    try:
        from evaluation import EvaluationDataset
        from dataclasses import asdict
        
        dataset = EvaluationDataset()
        tc = dataset.add_test_case(
            question=question,
            ground_truth=ground_truth,
            category=category,
            difficulty=difficulty
        )
        
        return {
            "code": 200,
            "message": "Test case added successfully",
            "data": asdict(tc),
        }
    except Exception as e:
        logger.error(f"Failed to add test case: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": None,
        }


@app.delete("/evaluation/dataset/{index}")
async def remove_test_case(index: int):
    """
    删除指定索引的测试用例
    
    Args:
        index: 测试用例索引（从0开始）
    
    Returns:
        删除结果
    """
    try:
        from evaluation import EvaluationDataset
        
        dataset = EvaluationDataset()
        success = dataset.remove_test_case(index)
        
        if success:
            return {
                "code": 200,
                "message": f"Test case at index {index} removed successfully",
            }
        else:
            return {
                "code": 404,
                "message": f"Test case at index {index} not found",
            }
    except Exception as e:
        logger.error(f"Failed to remove test case: {e}")
        return {
            "code": 500,
            "message": str(e),
        }


@app.get("/evaluation/reports")
async def list_html_reports():
    """
    列出所有已生成的 HTML 报告
    
    Returns:
        HTML 报告文件列表
    """
    try:
        from evaluation import EvaluationReporter
        
        reporter = EvaluationReporter()
        reports = reporter.list_reports()
        
        return {
            "code": 200,
            "data": reports,
        }
    except Exception as e:
        logger.error(f"Failed to list reports: {e}")
        return {
            "code": 500,
            "message": str(e),
            "data": [],
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
