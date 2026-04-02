"""
性能监控模块
测量 RAG 系统各步骤的耗时，找出性能瓶颈
"""
import time
import logging
import functools
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from contextlib import contextmanager
import json
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class StepTiming:
    """单个步骤的计时记录"""
    step_name: str
    start_time: float
    end_time: float = 0.0
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def finish(self):
        self.end_time = time.time()
        self.duration_ms = (self.end_time - self.start_time) * 1000


@dataclass
class RequestTiming:
    """单次请求的完整计时记录"""
    request_id: str
    question: str
    start_time: datetime
    steps: List[StepTiming] = field(default_factory=list)
    total_duration_ms: float = 0.0
    
    def add_step(self, step: StepTiming):
        self.steps.append(step)
    
    def finish(self):
        if self.steps:
            self.total_duration_ms = sum(s.duration_ms for s in self.steps)
    
    def to_dict(self) -> Dict:
        return {
            "request_id": self.request_id,
            "question": self.question[:50] + "..." if len(self.question) > 50 else self.question,
            "start_time": self.start_time.isoformat(),
            "total_duration_ms": round(self.total_duration_ms, 2),
            "steps": [
                {
                    "name": s.step_name,
                    "duration_ms": round(s.duration_ms, 2),
                    "metadata": s.metadata,
                }
                for s in self.steps
            ]
        }
    
    def print_summary(self):
        """打印性能摘要（按业务执行顺序）"""
        print("\n" + "=" * 60)
        print("📊 性能监控报告")
        print("=" * 60)
        print(f"问题: {self.question[:50]}...")
        print(f"总耗时: {self.total_duration_ms:.0f}ms ({self.total_duration_ms/1000:.2f}s)")
        print("-" * 60)
        
        # 按执行顺序打印（保持 steps 列表的原始顺序）
        for i, step in enumerate(self.steps, 1):
            # 计算占比
            percent = (step.duration_ms / self.total_duration_ms * 100) if self.total_duration_ms > 0 else 0
            bar_length = int(percent / 5)  # 每 5% 一个 █
            bar = "█" * bar_length + "░" * (20 - bar_length)
            
            print(f"  {i}. {step.step_name:18} {step.duration_ms:8.0f}ms  {bar} {percent:5.1f}%")
        
        print("=" * 60)
        
        # 找出瓶颈（按耗时排序找最大的）
        if self.steps:
            bottleneck = max(self.steps, key=lambda x: x.duration_ms)
            print(f"⚠️  瓶颈: {bottleneck.step_name} ({bottleneck.duration_ms:.0f}ms)")
        print()


class PerformanceMonitor:
    """性能监控器（单例）"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._current_request: Optional[RequestTiming] = None
        self._history: List[RequestTiming] = []
        self._enabled = True
    
    def enable(self):
        self._enabled = True
    
    def disable(self):
        self._enabled = False
    
    def start_request(self, question: str) -> str:
        """开始一个新请求的计时"""
        if not self._enabled:
            return ""
        
        request_id = f"req_{int(time.time() * 1000)}"
        self._current_request = RequestTiming(
            request_id=request_id,
            question=question,
            start_time=datetime.now(),
        )
        logger.info(f"[Perf] Request started: {request_id}")
        return request_id
    
    def end_request(self, print_summary: bool = True):
        """结束当前请求的计时"""
        if not self._enabled or not self._current_request:
            return
        
        self._current_request.finish()
        
        if print_summary:
            self._current_request.print_summary()
        
        # 保存到历史
        self._history.append(self._current_request)
        
        # 只保留最近 100 条
        if len(self._history) > 100:
            self._history = self._history[-100:]
        
        result = self._current_request
        self._current_request = None
        return result
    
    @contextmanager
    def measure(self, step_name: str, **metadata):
        """
        测量某个步骤的耗时
        
        用法：
            with monitor.measure("向量检索"):
                docs = retriever.invoke(query)
        """
        if not self._enabled or not self._current_request:
            yield
            return
        
        step = StepTiming(
            step_name=step_name,
            start_time=time.time(),
            metadata=metadata,
        )
        
        try:
            yield
        finally:
            step.finish()
            self._current_request.add_step(step)
            logger.debug(f"[Perf] {step_name}: {step.duration_ms:.0f}ms")
    
    def record_step(self, step_name: str, duration_ms: float, **metadata):
        """直接记录一个步骤的耗时（用于无法使用 context manager 的场景）"""
        if not self._enabled or not self._current_request:
            return
        
        step = StepTiming(
            step_name=step_name,
            start_time=time.time() - duration_ms / 1000,
            metadata=metadata,
        )
        step.duration_ms = duration_ms
        step.end_time = time.time()
        self._current_request.add_step(step)
    
    def get_history(self, limit: int = 10) -> List[Dict]:
        """获取历史记录"""
        return [r.to_dict() for r in self._history[-limit:]]
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        if not self._history:
            return {"message": "No data yet"}
        
        # 计算各步骤的平均耗时
        step_durations: Dict[str, List[float]] = {}
        total_durations = []
        
        for req in self._history:
            total_durations.append(req.total_duration_ms)
            for step in req.steps:
                if step.step_name not in step_durations:
                    step_durations[step.step_name] = []
                step_durations[step.step_name].append(step.duration_ms)
        
        avg_by_step = {
            name: {
                "avg_ms": sum(durations) / len(durations),
                "min_ms": min(durations),
                "max_ms": max(durations),
                "count": len(durations),
            }
            for name, durations in step_durations.items()
        }
        
        return {
            "total_requests": len(self._history),
            "avg_total_ms": sum(total_durations) / len(total_durations),
            "min_total_ms": min(total_durations),
            "max_total_ms": max(total_durations),
            "by_step": avg_by_step,
        }
    
    def save_report(self, filepath: str = None):
        """保存性能报告到文件"""
        if filepath is None:
            filepath = Path(__file__).parent / "data" / "performance_report.json"
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        report = {
            "generated_at": datetime.now().isoformat(),
            "stats": self.get_stats(),
            "recent_requests": self.get_history(20),
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Performance report saved to: {filepath}")


# 全局监控器实例
monitor = PerformanceMonitor()


# ========== 装饰器 ==========

def timed(step_name: str = None):
    """
    计时装饰器
    
    用法：
        @timed("意图识别")
        def classify_intent(query):
            ...
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            name = step_name or func.__name__
            with monitor.measure(name):
                return func(*args, **kwargs)
        return wrapper
    return decorator


def timed_async(step_name: str = None):
    """异步函数的计时装饰器"""
    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            name = step_name or func.__name__
            with monitor.measure(name):
                return await func(*args, **kwargs)
        return wrapper
    return decorator


# ========== 测试 ==========

def test_monitor():
    """测试性能监控"""
    print("Testing performance monitor...")
    
    # 开始请求
    monitor.start_request("测试问题：拼多多如何开店？")
    
    # 模拟各步骤
    with monitor.measure("意图识别"):
        time.sleep(0.5)
    
    with monitor.measure("向量检索"):
        time.sleep(0.3)
    
    with monitor.measure("Rerank"):
        time.sleep(0.2)
    
    with monitor.measure("LLM 生成"):
        time.sleep(1.0)
    
    # 结束请求
    monitor.end_request()
    
    # 打印统计
    print("\n统计信息:")
    print(json.dumps(monitor.get_stats(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    test_monitor()

