"""
评估数据集管理
用于创建、加载、保存测试问答对
"""
import json
import os
from typing import List, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# 数据集存储路径
DATASET_DIR = os.path.join(os.path.dirname(__file__), "datasets")
DEFAULT_DATASET_FILE = os.path.join(DATASET_DIR, "test_questions.json")


@dataclass
class TestCase:
    """单个测试用例"""
    question: str                    # 用户问题
    ground_truth: str               # 标准答案（人工标注）
    category: Optional[str] = None  # 问题类别（rule/methodology/practice/analysis）
    difficulty: Optional[str] = None  # 难度（easy/medium/hard）
    

class EvaluationDataset:
    """评估数据集管理器"""
    
    def __init__(self, dataset_path: str = DEFAULT_DATASET_FILE):
        self.dataset_path = dataset_path
        self.test_cases: List[TestCase] = []
        self._ensure_dir()
        self._load()
    
    def _ensure_dir(self):
        """确保目录存在"""
        os.makedirs(os.path.dirname(self.dataset_path), exist_ok=True)
    
    def _load(self):
        """加载数据集"""
        if os.path.exists(self.dataset_path):
            try:
                with open(self.dataset_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.test_cases = [TestCase(**item) for item in data.get("test_cases", [])]
                logger.info(f"Loaded {len(self.test_cases)} test cases from {self.dataset_path}")
            except Exception as e:
                logger.error(f"Failed to load dataset: {e}")
                self.test_cases = []
        else:
            # 创建默认数据集
            self._create_default_dataset()
    
    def _create_default_dataset(self):
        """创建默认的电商运营测试数据集"""
        self.test_cases = [
            # ========== 平台规则类 ==========
            TestCase(
                question="拼多多有哪些常见的违规行为？",
                ground_truth="拼多多常见违规行为包括：虚假宣传、刷单炒信、售假、延迟发货、虚假发货、价格欺诈、商品信息不符等。严重违规可能导致店铺被降权、限制流量甚至封店。",
                category="rule",
                difficulty="easy"
            ),
            TestCase(
                question="拼多多店铺被处罚后如何申诉？",
                ground_truth="店铺被处罚后，可以通过商家后台-店铺管理-违规记录中查看违规详情并提交申诉，需要准备相关凭证材料，如聊天记录、发货凭证、商品实物照片等。",
                category="rule",
                difficulty="medium"
            ),
            TestCase(
                question="拼多多如何开店？",
                ground_truth="拼多多开店流程：1.注册拼多多商家账号；2.选择店铺类型（个人店/企业店）；3.提交身份证/营业执照等资质材料；4.等待平台审核（1-3个工作日）；5.缴纳保证金；6.完成店铺基础设置后即可上架商品。",
                category="rule",
                difficulty="easy"
            ),
            
            # ========== 运营方法论类 ==========
            TestCase(
                question="拼多多新店如何快速起量？",
                ground_truth="新店起量策略：1.选择竞争相对较小的蓝海类目；2.优化标题关键词提高搜索曝光；3.参加新手专属活动；4.设置优惠券和限时折扣引流；5.通过多多进宝推广；6.提升商品评分和店铺DSR。",
                category="methodology",
                difficulty="medium"
            ),
            TestCase(
                question="如何提高店铺转化率？",
                ground_truth="提高转化率的方法：1.优化主图突出卖点和价格优势；2.完善详情页增加购买信心；3.设置合理的价格策略；4.提供优质客服及时响应；5.积累好评和买家秀；6.参加平台活动获取流量标签。",
                category="methodology",
                difficulty="medium"
            ),
            TestCase(
                question="拼多多标题怎么优化？",
                ground_truth="标题优化要点：1.核心关键词放前面（搜索权重高）；2.包含品类词、属性词、长尾词；3.字数控制在30字左右；4.避免堆砌重复关键词；5.参考竞品热卖款标题；6.定期根据数据调整优化。",
                category="methodology",
                difficulty="medium"
            ),
            
            # ========== 实战经验类 ==========
            TestCase(
                question="拼多多如何选品？",
                ground_truth="选品要点：1.分析市场需求（搜索热度、竞争度）；2.评估利润空间（成本+运费+推广费）；3.考察供应链稳定性；4.关注季节性和趋势品；5.避开品牌侵权风险；6.可以从1688等平台找货源对比。",
                category="practice",
                difficulty="hard"
            ),
            TestCase(
                question="如何处理差评？",
                ground_truth="处理差评方法：1.第一时间联系买家了解原因；2.诚恳道歉并提供解决方案（退款/补发/优惠券）；3.争取买家修改或追评；4.合理的差评可以申诉删除；5.从差评中总结问题改进产品和服务。",
                category="practice",
                difficulty="medium"
            ),
            
            # ========== 行业分析类 ==========
            TestCase(
                question="拼多多和淘宝的主要区别是什么？",
                ground_truth="主要区别：1.用户群体（拼多多下沉市场占比高）；2.价格定位（拼多多强调性价比和低价）；3.运营模式（拼多多重社交裂变、单品爆款）；4.流量分配（拼多多算法推荐为主）；5.入驻门槛（拼多多相对较低）。",
                category="analysis",
                difficulty="medium"
            ),
            TestCase(
                question="电商行业有哪些发展趋势？",
                ground_truth="发展趋势：1.直播电商持续增长；2.私域流量运营重要性提升；3.内容电商（种草-转化）模式兴起；4.跨境电商机会增多；5.AI智能化运营工具普及；6.即时零售和本地生活融合。",
                category="analysis",
                difficulty="hard"
            ),
        ]
        self.save()
        logger.info(f"Created default dataset with {len(self.test_cases)} test cases")
    
    def save(self):
        """保存数据集"""
        data = {
            "version": "1.0",
            "updated_at": datetime.now().isoformat(),
            "description": "电商运营知识库评估数据集",
            "test_cases": [asdict(tc) for tc in self.test_cases]
        }
        with open(self.dataset_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved {len(self.test_cases)} test cases to {self.dataset_path}")
    
    def add_test_case(
        self, 
        question: str, 
        ground_truth: str, 
        category: Optional[str] = None, 
        difficulty: Optional[str] = None
    ) -> TestCase:
        """添加测试用例"""
        tc = TestCase(
            question=question, 
            ground_truth=ground_truth, 
            category=category, 
            difficulty=difficulty
        )
        self.test_cases.append(tc)
        self.save()
        return tc
    
    def remove_test_case(self, index: int) -> bool:
        """删除测试用例"""
        if 0 <= index < len(self.test_cases):
            self.test_cases.pop(index)
            self.save()
            return True
        return False
    
    def get_by_category(self, category: str) -> List[TestCase]:
        """按类别获取测试用例"""
        return [tc for tc in self.test_cases if tc.category == category]
    
    def get_by_difficulty(self, difficulty: str) -> List[TestCase]:
        """按难度获取测试用例"""
        return [tc for tc in self.test_cases if tc.difficulty == difficulty]
    
    def get_all(self) -> List[TestCase]:
        """获取所有测试用例"""
        return self.test_cases
    
    def count(self) -> int:
        """获取测试用例数量"""
        return len(self.test_cases)
    
    def to_dict_list(self) -> List[dict]:
        """转换为字典列表"""
        return [asdict(tc) for tc in self.test_cases]

