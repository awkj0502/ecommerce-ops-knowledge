"""
定时任务调度模块
使用 APScheduler 实现规则自动更新
"""
import logging
from typing import Optional
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# 全局调度器实例
_scheduler = None


def get_scheduler():
    """
    获取调度器单例
    
    延迟导入 APScheduler，避免在不需要时加载
    """
    global _scheduler
    if _scheduler is None:
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            _scheduler = BackgroundScheduler()
            logger.info("APScheduler initialized")
        except ImportError:
            logger.warning("APScheduler not installed. Run: poetry add apscheduler")
            return None
    return _scheduler


def rule_update_job():
    """
    规则更新任务
    
    这个函数会被定时调度器调用
    """
    logger.info(f"[{datetime.now()}] Running scheduled rule update job...")
    try:
        from rule_updater import RuleUpdater
        
        updater = RuleUpdater()
        record = updater.update()
        
        logger.info(
            f"Scheduled update completed: "
            f"{record.new_rules} new, {record.updated_rules} updated, "
            f"{record.unchanged_rules} unchanged"
        )
        
        return record
        
    except Exception as e:
        logger.error(f"Scheduled update failed: {e}")
        return None


def start_scheduler(
    update_hour: int = 2,
    update_minute: int = 0,
    enable_daily: bool = True,
    enable_startup: bool = False,
):
    """
    启动定时任务调度器
    
    Args:
        update_hour: 每日更新时间（小时，0-23）
        update_minute: 每日更新时间（分钟，0-59）
        enable_daily: 是否启用每日定时更新
        enable_startup: 是否在启动时立即执行一次更新
    """
    scheduler = get_scheduler()
    
    if scheduler is None:
        logger.warning("Scheduler not available, skipping initialization")
        return False
    
    try:
        from apscheduler.triggers.cron import CronTrigger
        
        if enable_daily:
            # 添加每日更新任务
            scheduler.add_job(
                rule_update_job,
                trigger=CronTrigger(hour=update_hour, minute=update_minute),
                id="daily_rule_update",
                name="每日规则更新",
                replace_existing=True,
            )
            logger.info(
                f"Scheduled daily rule update at {update_hour:02d}:{update_minute:02d}"
            )
        
        if not scheduler.running:
            scheduler.start()
            logger.info("Scheduler started successfully")
        
        # 如果启用启动时更新，添加一个一次性任务
        if enable_startup:
            logger.info("Startup update enabled, will run update in 10 seconds...")
            from apscheduler.triggers.date import DateTrigger
            from datetime import timedelta
            
            scheduler.add_job(
                rule_update_job,
                trigger=DateTrigger(run_date=datetime.now() + timedelta(seconds=10)),
                id="startup_rule_update",
                name="启动时规则更新",
                replace_existing=True,
            )
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to start scheduler: {e}")
        return False


def stop_scheduler():
    """停止调度器"""
    global _scheduler
    if _scheduler and _scheduler.running:
        _scheduler.shutdown()
        logger.info("Scheduler stopped")
        _scheduler = None


def trigger_update_now() -> Optional[dict]:
    """
    立即触发一次更新
    
    Returns:
        更新记录，如果失败返回 None
    """
    logger.info("Triggering immediate rule update...")
    return rule_update_job()


def get_scheduler_status() -> dict:
    """
    获取调度器状态
    
    Returns:
        调度器状态信息
    """
    scheduler = get_scheduler()
    
    if scheduler is None:
        return {
            "available": False,
            "running": False,
            "jobs": [],
            "message": "APScheduler not installed",
        }
    
    jobs = []
    for job in scheduler.get_jobs():
        jobs.append({
            "id": job.id,
            "name": job.name,
            "next_run_time": str(job.next_run_time) if job.next_run_time else None,
        })
    
    return {
        "available": True,
        "running": scheduler.running,
        "jobs": jobs,
        "message": "OK",
    }


# ========== 测试 ==========

def test_scheduler():
    """测试调度器"""
    print("Testing scheduler...")
    
    # 获取状态
    status = get_scheduler_status()
    print(f"Status: {status}")
    
    # 启动调度器（使用较短的间隔进行测试）
    if status["available"]:
        start_scheduler(
            update_hour=datetime.now().hour,
            update_minute=(datetime.now().minute + 1) % 60,
            enable_daily=True,
        )
        
        status = get_scheduler_status()
        print(f"After start: {status}")
        
        # 停止调度器
        import time
        time.sleep(2)
        stop_scheduler()
        print("Scheduler stopped")
    else:
        print("Scheduler not available")


if __name__ == "__main__":
    test_scheduler()


