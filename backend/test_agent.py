"""
Agent 接口测试脚本
用于测试多数据源 Agent 和记忆持久化功能

支持两个接口：
- /agent/chat：直接调用 Agent
- /chat/invoke：通过 LangServe 调用（前端使用）

注意：前端需要维护 chat_history，每次请求时传入历史对话
"""
import requests
import json
import time

BASE_URL = "http://localhost:8080"


def test_agent(question: str, thread_id: str = "user_001", chat_history: list = None):
    """
    测试 /agent/chat 接口（直接调用 Agent）
    
    Returns:
        回答内容（用于累积 chat_history）
    """
    print(f"\n{'='*60}")
    print(f"[/agent/chat] 直接调用 Agent")
    print(f"问题: {question}")
    print(f"会话ID: {thread_id}")
    print(f"历史对话轮数: {len(chat_history) if chat_history else 0}")
    print("-" * 60)
    
    response = requests.post(
        f"{BASE_URL}/agent/chat",
        json={
            "question": question,
            "thread_id": thread_id,
            "chat_history": chat_history or []
        }
    )
    
    answer = ""
    if response.status_code == 200:
        result = response.json()
        answer = result.get('response', '无回复')
        print(f"回答: {answer[:500]}...")  # 截断显示
    else:
        print(f"错误: {response.status_code} - {response.text}")
    
    print("=" * 60)
    return answer


def test_stream(question: str, thread_id: str = "user_001", chat_history: list = None):
    """
    测试 /agent/stream 接口（流式输出 SSE）
    
    Returns:
        完整回答内容
    """
    print(f"\n{'='*60}")
    print(f"[/agent/stream] 流式输出（SSE）")
    print(f"问题: {question}")
    print(f"会话ID: {thread_id}")
    print("-" * 60)
    print("流式输出：", end="", flush=True)
    
    full_content = ""
    
    try:
        response = requests.post(
            f"{BASE_URL}/agent/stream",
            json={
                "question": question,
                "thread_id": thread_id,
                "chat_history": chat_history or []
            },
            stream=True  # 启用流式接收
        )
        
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    # 解析 SSE 格式: data: {...}
                    line_str = line.decode('utf-8')
                    if line_str.startswith('data: '):
                        data = json.loads(line_str[6:])
                        
                        if data.get('type') == 'token':
                            content = data.get('content', '')
                            print(content, end="", flush=True)
                            full_content += content
                        elif data.get('type') == 'end':
                            print("\n[流式输出结束]")
                        elif data.get('type') == 'error':
                            print(f"\n[错误] {data.get('content')}")
        else:
            print(f"\n错误: {response.status_code} - {response.text}")
    
    except Exception as e:
        print(f"\n请求异常: {e}")
    
    print("=" * 60)
    return full_content


def test_chat(question: str, thread_id: str = "user_001", chat_history: list = None):
    """
    测试 /chat/invoke 接口（LangServe，前端使用）
    
    Returns:
        回答内容（用于累积 chat_history）
    """
    print(f"\n{'='*60}")
    print(f"[/chat/invoke] LangServe 接口（前端使用）")
    print(f"问题: {question}")
    print(f"会话ID: {thread_id}")
    print(f"历史对话轮数: {len(chat_history) if chat_history else 0}")
    print("-" * 60)
    
    response = requests.post(
        f"{BASE_URL}/chat/invoke",
        json={
            "input": {
                "question": question,
                "chat_history": chat_history or [],
                "thread_id": thread_id
            }
        }
    )
    
    answer = ""
    if response.status_code == 200:
        result = response.json()
        answer = result.get("output", "无回复")
        print(f"回答: {answer[:500]}...")  # 截断显示
    else:
        print(f"错误: {response.status_code} - {response.text}")
    
    print("=" * 60)
    return answer


def test_memory_agent():
    """测试 /agent/chat 的多轮对话（前端维护 chat_history）"""
    print("\n" + "=" * 60)
    print("测试 /agent/chat 多轮对话（前端维护 chat_history）")
    print("=" * 60)
    
    thread_id = "agent_memory_test"
    chat_history = []  # 前端维护的历史对话
    
    # 第一轮
    q1 = "我是做食品类目的拼多多店铺"
    a1 = test_agent(q1, thread_id, chat_history)
    chat_history.append({"human": q1, "ai": a1})
    
    # 第二轮
    q2 = "适合我的活动有哪些？"
    a2 = test_agent(q2, thread_id, chat_history)
    chat_history.append({"human": q2, "ai": a2})
    
    # 第三轮
    q3 = "帮我计算一下，成本10元，售价25元，利润率是多少"
    a3 = test_agent(q3, thread_id, chat_history)
    chat_history.append({"human": q3, "ai": a3})


def test_memory_chat():
    """测试 /chat/invoke 的多轮对话（前端维护 chat_history）"""
    print("\n" + "=" * 60)
    print("测试 /chat/invoke 多轮对话（前端维护 chat_history）")
    print("=" * 60)
    
    thread_id = "chat_memory_test"
    chat_history = []  # 前端维护的历史对话
    
    # 第一轮
    q1 = "我是做服装类目的拼多多店铺"
    a1 = test_chat(q1, thread_id, chat_history)
    chat_history.append({"human": q1, "ai": a1})
    
    # 第二轮
    q2 = "我的店铺最近流量下降了"
    a2 = test_chat(q2, thread_id, chat_history)
    chat_history.append({"human": q2, "ai": a2})
    
    # 第三轮（测试上下文感知的意图识别）
    q3 = "为什么"
    a3 = test_chat(q3, thread_id, chat_history)
    chat_history.append({"human": q3, "ai": a3})


def test_context_aware_intent():
    """专门测试上下文感知的意图识别"""
    print("\n" + "=" * 60)
    print("测试上下文感知的意图识别")
    print("说明：第三个问题 '为什么' 单独看会被判断为 clarify")
    print("      但结合历史对话，应该被判断为 knowledge")
    print("=" * 60)
    
    thread_id = "context_intent_test"
    chat_history = []
    
    # 第一轮：建立上下文
    q1 = "我是做服装类目的拼多多店铺"
    print(f"\n>>> 第一轮: {q1}")
    a1 = test_chat(q1, thread_id, chat_history)
    chat_history.append({"human": q1, "ai": a1})
    
    # 第二轮：具体问题
    q2 = "我的店铺最近流量下降了"
    print(f"\n>>> 第二轮: {q2}")
    a2 = test_chat(q2, thread_id, chat_history)
    chat_history.append({"human": q2, "ai": a2})
    
    # 第三轮：模糊问题（需要上下文才能理解）
    q3 = "为什么"
    print(f"\n>>> 第三轮: {q3} （这个问题需要上下文才能理解）")
    a3 = test_chat(q3, thread_id, chat_history)
    chat_history.append({"human": q3, "ai": a3})
    
    print("\n" + "-" * 60)
    print("测试结果分析：")
    print("- 如果第三轮返回 '您的问题不太清晰'，说明意图识别没有正确使用历史对话")
    print("- 如果第三轮返回关于流量下降原因的回答，说明上下文感知正常")
    print("-" * 60)


def test_different_tools():
    """测试不同工具的调用"""
    print("\n" + "=" * 60)
    print("测试不同工具调用")
    print("=" * 60)
    
    # 测试知识库查询
    test_agent("拼多多百亿补贴怎么报名？")
    
    # 测试计算器
    test_agent("帮我计算：成本65元，售价100元，利润率是多少？")
    
    # 测试数据库查询
    test_agent("查一下最近7天的销售数据")


def compare_two_apis():
    """对比两个接口"""
    print("\n" + "=" * 60)
    print("对比两个接口（相同问题）")
    print("=" * 60)
    
    question = "拼多多活动报名条件是什么？"
    
    print("\n>>> 使用 /agent/chat 接口:")
    test_agent(question, "compare_test")
    
    print("\n>>> 使用 /chat/invoke 接口:")
    test_chat(question, "compare_test")


def test_long_term_memory():
    """
    测试长期记忆（用户画像）
    验证用户常问话题能被记录并影响后续回答
    """
    print("\n" + "=" * 50)
    print("长期记忆测试（用户画像）")
    print("=" * 50)
    
    thread_id = "long_term_test_user"
    
    # 第一轮：问几个关于活动的问题（建立话题偏好）
    questions_round1 = [
        "拼多多有哪些活动可以报名？",
        "百亿补贴活动怎么参加？",
        "双十一活动报名条件是什么？",
    ]
    
    print("\n【第一轮】建立用户话题偏好...")
    chat_history = []
    for q in questions_round1:
        print(f"\n>>> 问题: {q}")
        resp = test_chat(q, thread_id, chat_history)
        chat_history.append({"human": q, "ai": resp if resp else ""})
        time.sleep(1)
    
    print("\n" + "-" * 50)
    print("第一轮完成，用户话题偏好已记录")
    print("-" * 50)
    
    # 模拟新会话（清空 chat_history，但长期记忆应保留）
    print("\n【第二轮】模拟新会话，验证长期记忆...")
    new_chat_history = []
    
    # 问一个简短问题，看 Agent 是否根据用户画像个性化回答
    short_question = "有什么推荐的？"
    print(f"\n>>> 问题: {short_question}")
    print("（期望：Agent 应根据用户常问'活动'相关话题，推荐活动相关内容）")
    test_chat(short_question, thread_id, new_chat_history)
    
    print("\n" + "=" * 50)
    print("长期记忆测试完成")
    print("=" * 50)


if __name__ == "__main__":
    print("=" * 60)
    print("电商运营 Agent 测试")
    print("请确保后端已启动: python main.py")
    print("=" * 60)
    
    # 选择测试项目
    print("\n请选择测试项目:")
    print("1. /agent/chat 单次问答")
    print("2. /chat/invoke 单次问答（LangServe）")
    print("3. /agent/stream 流式输出测试 ★ (新)")
    print("4. /agent/chat 多轮对话测试")
    print("5. /chat/invoke 多轮对话测试")
    print("6. 上下文感知意图识别测试 ★")
    print("7. 不同工具调用测试")
    print("8. 对比两个接口")
    print("9. 自定义问题")
    print("10. 长期记忆测试（用户画像）★")
    
    choice = input("\n请输入选项 (1-10): ").strip()
    
    if choice == "1":
        test_agent("拼多多活动报名条件是什么？")
    elif choice == "2":
        test_chat("拼多多活动报名条件是什么？")
    elif choice == "3":
        print("\n流式输出测试 - 逐字显示回答")
        test_stream("拼多多有哪些活动可以报名？请详细介绍一下。")
    elif choice == "4":
        test_memory_agent()
    elif choice == "5":
        test_memory_chat()
    elif choice == "6":
        test_context_aware_intent()
    elif choice == "7":
        test_different_tools()
    elif choice == "8":
        compare_two_apis()
    elif choice == "9":
        print("\n选择接口:")
        print("a. /agent/chat")
        print("b. /chat/invoke")
        print("c. /agent/stream (流式)")
        api_choice = input("请选择 (a/b/c): ").strip().lower()
        
        question = input("请输入您的问题: ")
        thread_id = input("请输入会话ID (直接回车使用默认): ").strip() or "default"
        
        if api_choice == "b":
            test_chat(question, thread_id)
        elif api_choice == "c":
            test_stream(question, thread_id)
        else:
            test_agent(question, thread_id)
    elif choice == "10":
        test_long_term_memory()
    else:
        print("无效选项，使用默认测试")
        test_agent("你好，请介绍一下你的功能")
