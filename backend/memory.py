"""
记忆持久化模块
- 短期记忆：SqliteSaver（会话内多轮对话）
- 长期记忆：UserMemoryStore（跨会话用户画像）
"""
import os
import sqlite3
import json
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 数据库路径（项目根目录/checkpoints/memory.db）
CHECKPOINTS_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")
DB_PATH = os.path.join(CHECKPOINTS_DIR, "memory.db")


# ========== 短期记忆（Checkpointer）==========

_checkpointer: Optional[SqliteSaver] = None

def get_checkpointer() -> SqliteSaver:
    """
    获取 SQLite Checkpointer 单例
    用于 Agent 状态持久化（多轮对话）
    
    Returns:
        SqliteSaver 实例
    """
    global _checkpointer
    
    if _checkpointer is None:
        # 确保目录存在
        os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
        
        # 创建 SQLite 连接
        conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _checkpointer = SqliteSaver(conn)
        
        logger.info(f"Checkpointer initialized with SQLite: {DB_PATH}")
    
    return _checkpointer


# ========== 长期记忆（用户画像）==========

class UserProfile(BaseModel):
    """用户画像模型"""
    user_id: str = Field(description="用户唯一标识")
    shop_type: Optional[str] = Field(default=None, description="店铺类型：食品、服装、数码等")
    platform: str = Field(default="拼多多", description="主要运营平台")
    common_topics: List[str] = Field(default_factory=list, description="常问话题")
    preferences: Dict[str, Any] = Field(default_factory=dict, description="用户偏好")
    last_active: Optional[str] = Field(default=None, description="最后活跃时间")
    created_at: Optional[str] = Field(default=None, description="创建时间")


class UserMemoryStore:
    """
    用户长期记忆存储
    使用 SQLite 存储用户画像和偏好
    """
    
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()
        logger.info(f"UserMemoryStore initialized: {db_path}")
    
    def _get_conn(self) -> sqlite3.Connection:
        """获取数据库连接"""
        return sqlite3.connect(self.db_path)
    
    def _init_db(self):
        """初始化数据库表"""
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    shop_type TEXT,
                    platform TEXT DEFAULT '拼多多',
                    common_topics TEXT,
                    preferences TEXT,
                    last_active TEXT,
                    created_at TEXT
                )
            """)
            conn.commit()
    
    def get_profile(self, user_id: str) -> Optional[UserProfile]:
        """获取用户画像"""
        with self._get_conn() as conn:
            cursor = conn.execute(
                "SELECT * FROM user_profiles WHERE user_id = ?",
                (user_id,)
            )
            row = cursor.fetchone()
            
            if row:
                return UserProfile(
                    user_id=row[0],
                    shop_type=row[1],
                    platform=row[2] or "拼多多",
                    common_topics=json.loads(row[3]) if row[3] else [],
                    preferences=json.loads(row[4]) if row[4] else {},
                    last_active=row[5],
                    created_at=row[6],
                )
        return None
    
    def save_profile(self, profile: UserProfile):
        """保存用户画像"""
        now = datetime.now().isoformat()
        if not profile.created_at:
            profile.created_at = now
        profile.last_active = now
        
        with self._get_conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO user_profiles 
                (user_id, shop_type, platform, common_topics, preferences, last_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                profile.user_id,
                profile.shop_type,
                profile.platform,
                json.dumps(profile.common_topics, ensure_ascii=False),
                json.dumps(profile.preferences, ensure_ascii=False),
                profile.last_active,
                profile.created_at,
            ))
            conn.commit()
        
        logger.info(f"Saved profile for user: {profile.user_id}")
    
    def update_topics(self, user_id: str, topic: str):
        """更新用户常问话题"""
        profile = self.get_profile(user_id)
        if not profile:
            profile = UserProfile(user_id=user_id)
        
        if topic not in profile.common_topics:
            profile.common_topics.append(topic)
            # 只保留最近 10 个话题
            profile.common_topics = profile.common_topics[-10:]
        
        self.save_profile(profile)
    
    def update_preference(self, user_id: str, key: str, value: Any):
        """更新用户偏好"""
        profile = self.get_profile(user_id)
        if not profile:
            profile = UserProfile(user_id=user_id)
        
        profile.preferences[key] = value
        self.save_profile(profile)


# ========== 单例 ==========

_memory_store: Optional[UserMemoryStore] = None

def get_memory_store() -> UserMemoryStore:
    """获取记忆存储单例"""
    global _memory_store
    if _memory_store is None:
        _memory_store = UserMemoryStore()
    return _memory_store

