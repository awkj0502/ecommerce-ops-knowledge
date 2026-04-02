"""
查看 memory.db 数据库内容
用于调试和验证记忆存储
"""
import sqlite3
import json
import pickle
from pathlib import Path
from datetime import datetime

# 尝试导入 msgpack
try:
    import msgpack
    HAS_MSGPACK = True
except ImportError:
    HAS_MSGPACK = False
    print("⚠️ msgpack not installed. Run: pip install msgpack")

# 数据库路径
DB_PATH = Path(__file__).parent.parent / "checkpoints" / "memory.db"


def decode_value(value, value_type=None):
    """尝试解码二进制数据"""
    if value is None:
        return "NULL"
    
    if isinstance(value, bytes):
        # 如果明确知道是 msgpack 类型
        if value_type == "msgpack" and HAS_MSGPACK:
            try:
                decoded = msgpack.unpackb(value, raw=False)
                return decode_langchain_message(decoded)
            except Exception as e:
                pass
        
        # 尝试 msgpack 解码
        if HAS_MSGPACK:
            try:
                decoded = msgpack.unpackb(value, raw=False)
                return decode_langchain_message(decoded)
            except:
                pass
        
        # 尝试 JSON 解码
        try:
            decoded = json.loads(value.decode('utf-8'))
            return json.dumps(decoded, ensure_ascii=False, indent=2)
        except:
            pass
        
        # 尝试 pickle 解码
        try:
            decoded = pickle.loads(value)
            return repr(decoded)
        except:
            pass
        
        # 尝试直接 UTF-8 解码
        try:
            return value.decode('utf-8')
        except:
            pass
        
        return f"<binary, {len(value)} bytes>"
    
    return value


def decode_langchain_message(obj):
    """
    解码 LangChain 消息对象
    LangChain 使用 msgpack ExtType 存储消息
    """
    # 处理 ExtType
    if HAS_MSGPACK and hasattr(msgpack, 'ExtType') and isinstance(obj, msgpack.ExtType):
        try:
            # ExtType.data 是 bytes，需要用 msgpack 解码
            inner_data = msgpack.unpackb(obj.data, raw=False)
            return decode_langchain_message(inner_data)
        except Exception as e:
            return f"<ExtType code={obj.code}, error={e}>"
    
    # 处理包含 ExtType 的列表
    if isinstance(obj, list):
        # 检查是否是 LangChain 序列化格式: [module_path, class_name, kwargs_dict, ...]
        if len(obj) >= 2 and isinstance(obj[0], str) and 'langchain' in obj[0]:
            class_path = obj[0]
            class_name = obj[1] if len(obj) > 1 else ""
            
            # 提取消息类型
            msg_type = "unknown"
            if "human" in class_path.lower():
                msg_type = "human"
            elif ".ai" in class_path.lower() or "AIMessage" in str(class_name):
                msg_type = "ai"
            elif "tool" in class_path.lower():
                msg_type = "tool"
            elif "system" in class_path.lower():
                msg_type = "system"
            
            # 提取 kwargs（通常在第3个位置）
            content = ""
            for item in obj[2:]:
                if isinstance(item, dict):
                    content = item.get('content', '')
                    if not content and 'kwargs' in item:
                        content = item['kwargs'].get('content', '')
                    if content:
                        break
            
            if isinstance(content, bytes):
                content = content.decode('utf-8', errors='ignore')
            
            return {"type": msg_type, "content": str(content)[:200]}
        
        # 列表中可能包含 ExtType，递归处理
        results = []
        for item in obj:
            if HAS_MSGPACK and hasattr(msgpack, 'ExtType') and isinstance(item, msgpack.ExtType):
                decoded = decode_langchain_message(item)
                if decoded and isinstance(decoded, dict) and 'content' in decoded:
                    results.append(decoded)
            elif isinstance(item, dict) and 'content' in item:
                results.append(item)
        
        if results:
            return results[0] if len(results) == 1 else results
    
    # 处理元组（同列表）
    if isinstance(obj, tuple):
        return decode_langchain_message(list(obj))
    
    # 处理字典
    if isinstance(obj, dict):
        msg_type = obj.get('type', obj.get('role', 'unknown'))
        content = obj.get('content', '')
        
        if not content and 'kwargs' in obj:
            content = obj['kwargs'].get('content', '')
        
        if isinstance(content, bytes):
            content = content.decode('utf-8', errors='ignore')
        
        return {"type": msg_type, "content": str(content)[:200]}
    
    # 处理字符串
    if isinstance(obj, str):
        return {"type": "text", "content": obj[:200]}
    
    # 处理 bytes
    if isinstance(obj, bytes):
        try:
            return {"type": "text", "content": obj.decode('utf-8')[:200]}
        except:
            return {"type": "binary", "content": f"<{len(obj)} bytes>"}
    
    return {"type": "unknown", "content": str(obj)[:200]}


def format_decoded(obj, indent=0):
    """格式化解码后的对象"""
    prefix = "  " * indent
    
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        
        lines = ["{"]
        for k, v in obj.items():
            formatted_v = format_decoded(v, indent + 1)
            # 截断长内容
            if isinstance(formatted_v, str) and len(formatted_v) > 200:
                formatted_v = formatted_v[:200] + "..."
            lines.append(f"{prefix}  {k}: {formatted_v}")
        lines.append(f"{prefix}}}")
        return "\n".join(lines)
    
    elif isinstance(obj, list):
        if not obj:
            return "[]"
        if len(obj) > 5:
            # 只显示前5个元素
            items = [format_decoded(item, indent + 1) for item in obj[:5]]
            return f"[{len(obj)} items: " + ", ".join(str(i)[:50] for i in items) + ", ...]"
        return str(obj)
    
    elif isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except:
            return f"<bytes, {len(obj)}>"
    
    else:
        return str(obj)


def truncate(text, max_length=300):
    """截断长文本"""
    text = str(text)
    if len(text) > max_length:
        return text[:max_length] + "..."
    return text


def view_tables():
    """查看所有表"""
    if not DB_PATH.exists():
        print(f"❌ Database not found: {DB_PATH}")
        return
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    print("=" * 60)
    print(f"📂 Database: {DB_PATH}")
    print("=" * 60)
    print("\n📋 Tables:")
    
    for table in tables:
        table_name = table[0]
        cursor.execute(f"SELECT COUNT(*) FROM {table_name};")
        count = cursor.fetchone()[0]
        print(f"  - {table_name} ({count} rows)")
    
    conn.close()
    return [t[0] for t in tables]


def view_table_schema(table_name):
    """查看表结构"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute(f"PRAGMA table_info({table_name});")
    columns = cursor.fetchall()
    
    print(f"\n📐 Schema of '{table_name}':")
    for col in columns:
        cid, name, dtype, notnull, default, pk = col
        pk_mark = " [PK]" if pk else ""
        print(f"  {name}: {dtype}{pk_mark}")
    
    conn.close()
    return [col[1] for col in columns]


def view_table_data(table_name, limit=5):
    """查看表数据"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 获取列名
    cursor.execute(f"PRAGMA table_info({table_name});")
    columns = [col[1] for col in cursor.fetchall()]
    
    # 获取数据
    cursor.execute(f"SELECT * FROM {table_name} ORDER BY rowid DESC LIMIT {limit};")
    rows = cursor.fetchall()
    
    print(f"\n📊 Data in '{table_name}' (latest {limit} rows):")
    print("-" * 60)
    
    if not rows:
        print("  (empty)")
    
    for i, row in enumerate(rows):
        print(f"\n  🔹 Row {i + 1}:")
        for j, col_name in enumerate(columns):
            value = decode_value(row[j])
            value_str = truncate(value)
            
            # 多行内容缩进显示
            if '\n' in value_str:
                lines = value_str.split('\n')
                print(f"    {col_name}:")
                for line in lines[:10]:  # 最多显示 10 行
                    print(f"      {line}")
                if len(lines) > 10:
                    print(f"      ... ({len(lines) - 10} more lines)")
            else:
                print(f"    {col_name}: {value_str}")
    
    conn.close()


def view_checkpoints():
    """查看 LangGraph checkpoints（短期记忆/对话历史）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 检查是否存在 checkpoints 表
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints';")
    if not cursor.fetchone():
        print("\n⚠️ 'checkpoints' table not found")
        conn.close()
        return
    
    print("\n" + "=" * 60)
    print("🧠 Checkpoints (Short-term Memory / Conversation History)")
    print("=" * 60)
    
    # 获取所有 thread_id
    cursor.execute("SELECT DISTINCT thread_id FROM checkpoints;")
    threads = cursor.fetchall()
    
    print(f"\n📌 Total threads: {len(threads)}")
    
    # 从 writes 表读取消息（这里存储了实际的消息内容）
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='writes';")
    has_writes = cursor.fetchone() is not None
    
    for thread in threads[:5]:  # 最多显示 5 个线程
        thread_id = thread[0]
        print(f"\n  📍 Thread: {thread_id}")
        print("  " + "-" * 40)
        
        if has_writes:
            # 从 writes 表读取该线程的消息
            cursor.execute("""
                SELECT channel, type, value 
                FROM writes 
                WHERE thread_id = ? AND channel = 'messages' AND value IS NOT NULL
                ORDER BY checkpoint_id, idx
                LIMIT 20;
            """, (thread_id,))
            
            messages = cursor.fetchall()
            print(f"    💬 Messages: {len(messages)}")
            
            for i, (channel, value_type, value) in enumerate(messages[-6:]):  # 显示最近 6 条
                if value:
                    decoded = decode_value(value, value_type)
                    
                    # 尝试提取消息类型和内容
                    msg_type = "unknown"
                    content = ""
                    
                    if isinstance(decoded, dict) and 'type' in decoded:
                        msg_type = decoded.get('type', 'unknown')
                        content = str(decoded.get('content', ''))[:100]
                    
                    elif isinstance(decoded, list):
                        # 可能是消息列表，取第一个有效的
                        for item in decoded:
                            if isinstance(item, dict) and 'type' in item:
                                msg_type = item.get('type', 'unknown')
                                content = str(item.get('content', ''))[:100]
                                break
                    
                    elif isinstance(decoded, str):
                        # 检查是否还包含 ExtType（说明解析失败）
                        if "ExtType" in decoded:
                            # 尝试从字符串中提取信息
                            if "AIMessage" in decoded:
                                msg_type = "ai"
                            elif "ToolMessage" in decoded:
                                msg_type = "tool"
                            elif "HumanMessage" in decoded:
                                msg_type = "human"
                            elif "SystemMessage" in decoded:
                                msg_type = "system"
                            
                            # 尝试提取 content
                            import re
                            # 匹配 content\xd9\xe0 后面的内容（msgpack 编码的字符串）
                            content_match = re.search(r"content[^a-zA-Z\u4e00-\u9fff]*([a-zA-Z\u4e00-\u9fff][^\x00-\x1f]{10,100})", decoded)
                            if content_match:
                                content = content_match.group(1)[:100]
                            else:
                                content = "(解析中...)"
                        else:
                            # 普通字符串
                            content = decoded[:100]
                            if "human" in decoded.lower():
                                msg_type = "human"
                            elif "ai" in decoded.lower():
                                msg_type = "ai"
                    
                    # 显示格式化的消息
                    icon = {"human": "👤", "ai": "🤖", "tool": "🔧", "system": "⚙️", "text": "📝"}.get(msg_type, "💬")
                    # 清理换行符
                    content = str(content).replace('\n', ' ').replace('\r', '')
                    print(f"      {icon} [{msg_type}]: {content}...")
        else:
            # 从 checkpoints 表读取
            cursor.execute("""
                SELECT checkpoint 
                FROM checkpoints 
                WHERE thread_id = ? 
                ORDER BY checkpoint_id DESC 
                LIMIT 1;
            """, (thread_id,))
            
            row = cursor.fetchone()
            if row:
                checkpoint_data = decode_value(row[0])
                print(f"    {truncate(str(checkpoint_data), 300)}")
    
    conn.close()


def view_user_profiles():
    """查看用户画像（长期记忆）"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 检查是否存在 user_profiles 表
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='user_profiles';")
    if not cursor.fetchone():
        print("\n⚠️ 'user_profiles' table not found")
        conn.close()
        return
    
    print("\n" + "=" * 60)
    print("👤 User Profiles (Long-term Memory)")
    print("=" * 60)
    
    # 先查看表结构
    cursor.execute("PRAGMA table_info(user_profiles);")
    columns = cursor.fetchall()
    col_names = [col[1] for col in columns]
    print(f"\n  📐 Columns: {col_names}")
    
    cursor.execute("SELECT * FROM user_profiles;")
    rows = cursor.fetchall()
    
    if not rows:
        print("\n  (no user profiles)")
        conn.close()
        return
    
    print(f"\n  📊 Total profiles: {len(rows)}")
    
    for row in rows:
        print(f"\n  " + "-" * 40)
        
        # 根据列数处理
        for i, col_name in enumerate(col_names):
            if i < len(row):
                value = row[i]
                
                # 尝试解码
                if isinstance(value, bytes):
                    value = decode_value(value)
                elif isinstance(value, str) and value.startswith('{'):
                    try:
                        parsed = json.loads(value)
                        value = json.dumps(parsed, ensure_ascii=False, indent=4)
                    except:
                        pass
                
                # 截断长内容
                value_str = str(value) if value is not None else "(empty)"
                if len(value_str) > 300:
                    value_str = value_str[:300] + "..."
                
                print(f"    {col_name}: {value_str}")
    
    conn.close()


def main():
    """主函数"""
    print("\n" + "🔍 " * 20)
    print("      Memory Database Viewer")
    print("🔍 " * 20 + "\n")
    
    # 1. 查看所有表
    tables = view_tables()
    
    if not tables:
        return
    
    # 2. 查看 checkpoints（短期记忆）
    view_checkpoints()
    
    # 3. 查看 user_profiles（长期记忆）
    view_user_profiles()
    
    # 4. 查看其他表
    print("\n" + "=" * 60)
    print("📑 Other Tables")
    print("=" * 60)
    
    for table in tables:
        if table not in ['checkpoints', 'user_profiles', 'checkpoint_blobs', 'checkpoint_writes']:
            view_table_schema(table)
            view_table_data(table, limit=3)
    
    print("\n" + "=" * 60)
    print("✅ Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()

