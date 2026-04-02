"""
多数据源 Agent 模块
使用 LangChain 1.1.3 的 create_agent 构建 Agent
使用 Middleware 实现消息修剪
"""
import os
import logging
from typing import Optional, Dict, Any, List

from langchain.agents import create_agent  # ✅ LangChain 1.1.3 新 API
from langchain.agents.middleware.types import AgentMiddleware, AgentState  # ✅ Middleware
from langchain_core.messages import HumanMessage, AIMessage

from tools import get_all_tools, TOOLS_DESCRIPTION
from memory import get_checkpointer, get_memory_store  # SQLite 持久化记忆
from prompts import get_agent_system_prompt, get_domain_for_question  # Prompt 工程
from no_answer import NO_ANSWER_INSTRUCTION  # 无答案处理指令

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========== 消息修剪配置 ==========
MAX_MESSAGES = 10  # 最多保留 10 条消息（约 5 轮对话）


# ========== 消息修剪中间件（LangChain 1.1.3 Middleware）==========

class MessageTrimMiddleware(AgentMiddleware):
    """
    消息修剪中间件
    在模型调用前自动修剪历史消息，避免超出 token 上限
    
    兼容两种接口：
    1. (state: dict, runtime) -> dict
    2. (messages: List, **kwargs) -> List
    """
    name = "message_trim"
    
    def __init__(self, max_messages: int = MAX_MESSAGES):
        self.max_messages = max_messages
    
    def before_model(self, state_or_messages, runtime_or_kwargs=None, **kwargs):
        """
        模型调用前的钩子：修剪消息
        
        兼容两种接口形式
        """
        logger.info(f"[Middleware] before_model called!")
        logger.info(f"[Middleware] Input type: {type(state_or_messages)}")
        
        # 判断是哪种接口
        if isinstance(state_or_messages, list):
            # 接口 2：直接接收 messages 列表
            logger.info(f"[Middleware] Using interface 2 (messages list)")
            messages = state_or_messages
            trimmed = self._trim_messages(messages)
            return trimmed  # 直接返回裁剪后的列表
        else:
            # 接口 1：接收 state dict
            logger.info(f"[Middleware] Using interface 1 (state dict)")
            state = state_or_messages
            messages = state.get("messages", [])
            trimmed = self._trim_messages(messages)
            
            # ✅ 直接修改 state（尝试让修改生效）
            state["messages"] = trimmed
            logger.info(f"[Middleware] Modified state['messages'] to {len(trimmed)} items")
            
            # ✅ 返回空 dict（接口 1 期望 dict 类型）
            return {}
    
    def _trim_messages(self, messages):
        """
        裁剪消息的核心逻辑
        
        改进策略：保护 tool_calls 和 tool 响应的配对关系
        1. 找到所有 tool_calls + tool 响应的配对组
        2. 配对组作为整体，要么全保留，要么全删除
        3. 保留最后一条 system 消息
        4. 从前往后删除可删除的消息
        """
        logger.info(f"[Middleware] Current messages count: {len(messages)}")
        
        # 打印消息类型统计
        if messages:
            type_counts = {}
            for m in messages:
                msg_type = getattr(m, "type", None) or (m.get("role") if isinstance(m, dict) else "unknown")
                type_counts[msg_type] = type_counts.get(msg_type, 0) + 1
            logger.info(f"[Middleware] Message types: {type_counts}")
        
        if len(messages) <= self.max_messages:
            logger.info(f"[Middleware] No trimming needed")
            return messages
        
        # ========== 改进的安全裁剪策略 ==========
        # 第一步：找到所有 tool_calls 和其后续 tool 响应的配对组
        tool_call_groups = []  # [(start_idx, end_idx), ...]
        i = 0
        while i < len(messages):
            m = messages[i]
            msg_type = getattr(m, "type", None) or (m.get("role") if isinstance(m, dict) else "unknown")
            
            # 如果是 assistant 带 tool_calls
            if msg_type in ("ai", "assistant"):
                has_tool_calls = False
                if hasattr(m, "tool_calls") and m.tool_calls:
                    has_tool_calls = True
                elif isinstance(m, dict) and m.get("tool_calls"):
                    has_tool_calls = True
                
                if has_tool_calls:
                    # 找到这个 tool_calls 后面的所有 tool 响应
                    # 注意：tool_calls 和 tool 响应之间可能有 system 消息
                    group_start = i
                    group_indices = [i]  # 记录组内所有消息的索引
                    j = i + 1
                    found_tool = False
                    while j < len(messages):
                        next_msg = messages[j]
                        next_type = getattr(next_msg, "type", None) or (next_msg.get("role") if isinstance(next_msg, dict) else "unknown")
                        # tool 响应：加入组
                        if next_type == "tool":
                            group_indices.append(j)
                            found_tool = True
                            j += 1
                        # system 消息：跳过，继续查找
                        elif next_type == "system":
                            group_indices.append(j)
                            j += 1
                        # 其他消息类型（human, assistant）：结束查找
                        else:
                            break
                    
                    # 如果找到了 tool 响应，将整个组记录下来
                    if found_tool:
                        group_end = max(group_indices)
                        # 将组内所有索引都记录，确保 system 消息也被保护
                        tool_call_groups.append((group_start, group_end))
                    
                    i = j
                    continue
            i += 1
        
        logger.info(f"[Middleware] Found {len(tool_call_groups)} tool_call groups: {tool_call_groups}")
        
        # 第二步：标记每条消息是否可以删除
        can_delete = [True] * len(messages)
        
        # 保护所有 tool_call 组（作为整体不可删除）
        for start, end in tool_call_groups:
            for i in range(start, end + 1):
                can_delete[i] = False
        
        # 保护最后一条 system 消息
        for i in range(len(messages) - 1, -1, -1):
            msg_type = getattr(messages[i], "type", None) or (messages[i].get("role") if isinstance(messages[i], dict) else "unknown")
            if msg_type == "system":
                can_delete[i] = False
                break
        
        # 第三步：从前往后删除可删除的消息，直到总数 <= max_messages
        trimmed = []
        deleted_count = 0
        target_delete = len(messages) - self.max_messages
        
        for i, m in enumerate(messages):
            if deleted_count < target_delete and can_delete[i]:
                deleted_count += 1
                continue
            trimmed.append(m)
        
        logger.info(f"[Middleware] Final trimmed: {len(messages)} -> {len(trimmed)} (deleted {deleted_count} messages)")
        
        # 第四步：验证修剪后的消息序列是否合法
        # 确保没有孤立的 tool_calls 或 tool 响应
        for i, m in enumerate(trimmed):
            msg_type = getattr(m, "type", None) or (m.get("role") if isinstance(m, dict) else "unknown")
            if msg_type in ("ai", "assistant"):
                has_tool_calls = False
                if hasattr(m, "tool_calls") and m.tool_calls:
                    has_tool_calls = True
                elif isinstance(m, dict) and m.get("tool_calls"):
                    has_tool_calls = True
                
                if has_tool_calls:
                    # 检查后面是否有对应的 tool 响应
                    if i + 1 >= len(trimmed) or getattr(trimmed[i + 1], "type", None) != "tool":
                        logger.error(f"[Middleware] Invalid trimmed sequence: tool_calls at {i} has no tool response!")
        
        return trimmed
    
    def after_model(self, state: AgentState, runtime) -> dict:
        """模型调用后的钩子（不做处理）"""
        return {}
    
    def wrap_model_call(self, request, handler):
        """
        包装模型调用：在发送给 LLM 之前修改 messages
        
        这是最直接的修改方式，在请求发送前截获并修改
        """
        logger.info(f"[Middleware] wrap_model_call called!")
        logger.info(f"[Middleware] Request type: {type(request)}")
        
        # 尝试获取并修改 messages
        if hasattr(request, "messages"):
            messages = request.messages
            logger.info(f"[Middleware] Request has messages: {len(messages)}")
            
            if len(messages) > self.max_messages:
                trimmed = self._trim_messages(messages)
                request.messages = trimmed
                logger.info(f"[Middleware] Request messages trimmed: {len(messages)} -> {len(trimmed)}")
        elif hasattr(request, "__dict__"):
            logger.info(f"[Middleware] Request attrs: {list(request.__dict__.keys())}")
        
        # 调用原始 handler
        return handler(request)


# ========== Agent 基础系统 Prompt ==========
# 注意：这是基础 Prompt，动态领域 Prompt 会在 run_agent 中注入

AGENT_BASE_PROMPT = """你是一位专业的电商运营 AI 助手，为拼多多商家提供运营支持。

{tools_description}

工作原则：
1. 优先使用知识库查询专业问题
2. 需要最新信息时使用网页抓取
3. 涉及数据分析时使用数据查询
4. 需要计算时使用计算器
5. 如果工具无法解决，基于你的知识给出建议
6. 回答要专业、实用、有条理

""" + NO_ANSWER_INSTRUCTION + """

请根据用户问题，选择合适的工具并给出解答。
"""


# ========== Agent 创建（LangChain 1.1.3 + Middleware）==========

def create_ecommerce_agent(
    model_name: str = "openai:gpt-3.5-turbo",
    use_memory: bool = True,
    max_messages: int = MAX_MESSAGES,
):
    """
    创建电商运营 Agent（使用 LangChain 1.1.3 create_agent API + Middleware）
    
    Args:
        model_name: 模型名称（格式：provider:model）
        use_memory: 是否启用记忆（对话历史）
        max_messages: 最大消息数量（用于修剪）
        
    Returns:
        LangChain Agent Graph 实例
    """
    # 获取所有工具
    tools = get_all_tools()
    
    # 配置记忆（使用 SQLite 持久化，重启后不丢失）
    checkpointer = get_checkpointer() if use_memory else None
    
    # ✅ 创建消息修剪中间件
    trim_middleware = MessageTrimMiddleware(max_messages=max_messages)
    
    # ✅ 使用 LangChain 1.1.3 的 create_agent + middleware
    agent = create_agent(
        model=model_name,  # 支持 provider:model 格式
        tools=tools,
        system_prompt=AGENT_BASE_PROMPT.format(tools_description=TOOLS_DESCRIPTION),
        checkpointer=checkpointer,
        middleware=[trim_middleware],  # ✅ 使用 Middleware 实现消息修剪
    )
    
    logger.info(f"Created ecommerce agent with model: {model_name}, memory: {use_memory}, max_messages: {max_messages}")
    
    return agent


# ========== Agent 运行 ==========

def run_agent(
    agent,
    question: str,
    thread_id: str = "default",
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    运行 Agent 处理用户问题
    
    Args:
        agent: Agent 实例
        question: 用户问题
        thread_id: 会话 ID（用于记忆隔离）
        chat_history: 对话历史（可选）
        
    Returns:
        Agent 回复
    """
    # ========== 读取用户画像（长期记忆）==========
    user_context = ""
    try:
        memory_store = get_memory_store()
        profile = memory_store.get_profile(thread_id)
        
        if profile and profile.common_topics:
            topics_str = ", ".join(profile.common_topics[-5:])
            user_context += f"\n用户常关注的话题：{topics_str}"
        
        if profile and profile.preferences:
            prefs_str = ", ".join([f"{k}:{v}" for k, v in profile.preferences.items()])
            user_context += f"\n用户偏好：{prefs_str}"
        
        if user_context:
            logger.info(f"Loaded user profile for {thread_id}: {user_context[:100]}...")
    except Exception as e:
        logger.warning(f"Failed to load user profile: {e}")
    
    # ========== 动态生成领域 Prompt（Prompt 工程）==========
    domain_prompt = get_agent_system_prompt(question, TOOLS_DESCRIPTION)
    domain = get_domain_for_question(question)
    logger.info(f"[Prompt Engineering] Domain: {domain}")
    
    # ========== 构建消息（Middleware 会自动修剪）==========
    messages = []
    
    # 添加动态领域 Prompt（核心优化）
    messages.append({
        "role": "system",
        "content": domain_prompt
    })
    
    # 添加用户画像上下文（如果有）
    if user_context:
        messages.append({
            "role": "system", 
            "content": f"【用户画像】{user_context}\n请根据用户特点提供更精准的回答。"
        })
    
    # 添加历史对话（Middleware 会在模型调用前自动修剪）
    if chat_history:
        for msg in chat_history:
            if msg.get("human"):
                messages.append({"role": "user", "content": msg["human"]})
            if msg.get("ai"):
                messages.append({"role": "assistant", "content": msg["ai"]})
    
    # 添加当前问题
    messages.append({"role": "user", "content": question})
    
    logger.info(f"[run_agent] Sending {len(messages)} messages to Agent (Middleware will trim if needed)")
    
    # 配置（用于 checkpointer 的 thread_id）
    config = {"configurable": {"thread_id": thread_id}}
    
    # 运行 Agent（Middleware 会在模型调用前自动修剪消息）
    try:
        result = agent.invoke({"messages": messages}, config=config)
        
        # 提取最终回复
        if result and "messages" in result:
            final_message = result["messages"][-1]
            if hasattr(final_message, "content"):
                return final_message.content
        
        return "抱歉，处理您的问题时出现了错误。"
    
    except Exception as e:
        logger.error(f"Agent execution failed: {e}")
        return f"处理失败：{str(e)}"


# ========== 流式运行 ==========

def run_agent_stream(
    agent, 
    question: str, 
    thread_id: str = "default",
    chat_history: Optional[List[Dict[str, str]]] = None,
):
    """
    流式运行 Agent（用于实时输出）
    
    使用 stream_mode="messages" 获取逐 token 输出
    
    Args:
        agent: Agent 实例
        question: 用户问题
        thread_id: 会话 ID
        chat_history: 对话历史
        
    Yields:
        流式输出的内容块
    """
    # ========== 读取用户画像（与 run_agent 保持一致）==========
    user_context = ""
    try:
        memory_store = get_memory_store()
        profile = memory_store.get_profile(thread_id)
        
        if profile and profile.common_topics:
            topics_str = ", ".join(profile.common_topics[-5:])
            user_context += f"\n用户常关注的话题：{topics_str}"
        
        if profile and profile.preferences:
            prefs_str = ", ".join([f"{k}:{v}" for k, v in profile.preferences.items()])
            user_context += f"\n用户偏好：{prefs_str}"
    except Exception as e:
        logger.warning(f"Failed to load user profile: {e}")
    
    # ========== 动态生成领域 Prompt（Prompt 工程）==========
    domain_prompt = get_agent_system_prompt(question, TOOLS_DESCRIPTION)
    domain = get_domain_for_question(question)
    logger.info(f"[Prompt Engineering Stream] Domain: {domain}")
    
    # ========== 构建消息 ==========
    messages = []
    
    # 添加动态领域 Prompt
    messages.append({
        "role": "system",
        "content": domain_prompt
    })
    
    if user_context:
        messages.append({
            "role": "system", 
            "content": f"【用户画像】{user_context}\n请根据用户特点提供更精准的回答。"
        })
    
    if chat_history:
        for msg in chat_history:
            if msg.get("human"):
                messages.append({"role": "user", "content": msg["human"]})
            if msg.get("ai"):
                messages.append({"role": "assistant", "content": msg["ai"]})
    
    messages.append({"role": "user", "content": question})
    
    config = {"configurable": {"thread_id": thread_id}}
    
    # ✅ LangChain 1.1.3 流式输出（使用 messages 模式获取逐 token）
    try:
        for chunk in agent.stream({"messages": messages}, config=config, stream_mode="messages"):
            # chunk 格式: (message, metadata)
            if isinstance(chunk, tuple) and len(chunk) >= 1:
                message = chunk[0]
                if hasattr(message, "content") and message.content:
                    yield {
                        "type": "token",
                        "content": message.content,
                    }
            elif hasattr(chunk, "content") and chunk.content:
                yield {
                    "type": "token", 
                    "content": chunk.content,
                }
        
        # 流结束标记
        yield {"type": "end", "content": ""}
        
    except Exception as e:
        logger.error(f"Stream failed: {e}")
        yield {"type": "error", "content": str(e)}


# ========== 单例 Agent ==========

_agent_instance = None

def get_agent():
    """获取 Agent 单例"""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = create_ecommerce_agent()
    return _agent_instance
