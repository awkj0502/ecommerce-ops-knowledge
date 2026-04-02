"""
RAGAS 评估器
使用 RAGAS 框架评估 RAG 系统的质量

RAGAS 核心指标：
- Faithfulness（忠实度）：回答是否基于检索到的上下文，防止幻觉
- Answer Relevancy（答案相关性）：回答与问题的相关程度
- Context Precision（上下文精确度）：检索结果中相关内容的排名质量
- Context Recall（上下文召回率）：是否检索到了所有相关内容
"""
import os
import json
import logging
from typing import List, Dict, Any, Optional, Callable, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict

# 懒加载 RAGAS 相关依赖（可能未安装）
# from datasets import Dataset
# from langchain_openai import ChatOpenAI

from .dataset import EvaluationDataset, TestCase

logger = logging.getLogger(__name__)

# 评估结果存储路径
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


@dataclass
class EvaluationResult:
    """单个问题的评估结果"""
    question: str
    ground_truth: str
    answer: str
    contexts: List[str]
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


@dataclass 
class EvaluationReport:
    """评估报告"""
    evaluation_id: str
    timestamp: str
    total_questions: int
    successful_questions: int
    failed_questions: int
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_context_precision: float
    avg_context_recall: float
    overall_score: float
    details: List[Dict[str, Any]]
    errors: List[Dict[str, str]]


class RAGASEvaluator:
    """RAGAS 评估器"""
    
    def __init__(self, rag_chain_func: Optional[Callable] = None):
        """
        初始化评估器
        
        Args:
            rag_chain_func: RAG 链调用函数，接收 question 返回 (answer, contexts)
                            签名: async def func(question: str) -> Tuple[str, List[str]]
        """
        self.rag_chain_func = rag_chain_func
        self.dataset = EvaluationDataset()
        self._ensure_dir()
        
        # RAGAS 使用的 LLM（懒加载，只在运行评估时初始化）
        self._eval_llm = None
    
    @property
    def eval_llm(self):
        """懒加载评估 LLM"""
        if self._eval_llm is None:
            from langchain_openai import ChatOpenAI
            self._eval_llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0
            )
        return self._eval_llm
    
    def _ensure_dir(self):
        """确保结果目录存在"""
        os.makedirs(RESULTS_DIR, exist_ok=True)
    
    def set_rag_chain(self, rag_chain_func: Callable):
        """
        设置 RAG 链函数
        
        Args:
            rag_chain_func: 异步函数，接收问题，返回 (answer, contexts)
        """
        self.rag_chain_func = rag_chain_func
    
    async def run_evaluation(
        self,
        test_cases: Optional[List[TestCase]] = None,
        category: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> EvaluationReport:
        """
        运行 RAGAS 评估
        
        Args:
            test_cases: 指定的测试用例，为 None 则使用数据集中的用例
            category: 按类别筛选（rule/methodology/practice/analysis）
            difficulty: 按难度筛选（easy/medium/hard）
        
        Returns:
            EvaluationReport: 评估报告
        """
        if self.rag_chain_func is None:
            raise ValueError("RAG chain function not set. Call set_rag_chain() first.")
        
        # 获取测试用例
        if test_cases is None:
            test_cases = self.dataset.get_all()
            
            # 按类别筛选
            if category:
                test_cases = [tc for tc in test_cases if tc.category == category]
            
            # 按难度筛选
            if difficulty:
                test_cases = [tc for tc in test_cases if tc.difficulty == difficulty]
        
        if not test_cases:
            raise ValueError("No test cases found for evaluation")
        
        logger.info(f"Starting RAGAS evaluation with {len(test_cases)} test cases...")
        
        # 收集数据
        questions = []
        ground_truths = []
        answers = []
        contexts_list = []
        errors = []
        
        for i, tc in enumerate(test_cases):
            logger.info(f"Processing [{i+1}/{len(test_cases)}]: {tc.question[:40]}...")
            try:
                # 调用 RAG 系统获取回答和上下文
                answer, contexts = await self.rag_chain_func(tc.question)
                
                # 确保 contexts 是字符串列表
                if not contexts:
                    contexts = [""]
                
                questions.append(tc.question)
                ground_truths.append(tc.ground_truth)
                answers.append(answer)
                contexts_list.append(contexts)
                
            except Exception as e:
                logger.error(f"Error processing question '{tc.question}': {e}")
                errors.append({
                    "question": tc.question,
                    "error": str(e)
                })
                continue
        
        if not questions:
            raise ValueError("All test cases failed during RAG execution")
        
        # 运行 RAGAS 评估
        logger.info("Running RAGAS metrics evaluation...")
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            
            # 创建 RAGAS 数据集格式
            eval_dataset = Dataset.from_dict({
                "question": questions,
                "ground_truth": ground_truths,
                "answer": answers,
                "contexts": contexts_list,
            })
            
            result = evaluate(
                eval_dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                ],
                llm=self.eval_llm,
            )
        except ImportError as e:
            logger.warning(f"RAGAS/datasets not installed ({e}), using simplified evaluation")
            result = self._simplified_evaluation(questions, ground_truths, answers, contexts_list)
        
        # 生成报告
        report = self._generate_report(
            questions, ground_truths, answers, contexts_list, result, errors, len(test_cases)
        )
        
        # 保存报告
        self._save_report(report)
        
        logger.info(f"Evaluation completed. Overall score: {report.overall_score:.2%}")
        return report
    
    def _simplified_evaluation(
        self, 
        questions: List[str], 
        ground_truths: List[str], 
        answers: List[str], 
        contexts_list: List[List[str]]
    ) -> Dict[str, float]:
        """
        简化版评估（当 RAGAS 不可用时使用）
        基于简单的文本相似度计算
        """
        from difflib import SequenceMatcher
        
        faithfulness_scores = []
        relevancy_scores = []
        precision_scores = []
        recall_scores = []
        
        for answer, ground_truth, contexts in zip(answers, ground_truths, contexts_list):
            # 简单的相似度计算
            context_text = " ".join(contexts)
            
            # Faithfulness: 答案与上下文的重叠度
            faith = SequenceMatcher(None, answer.lower(), context_text.lower()).ratio()
            faithfulness_scores.append(faith)
            
            # Answer Relevancy: 答案与标准答案的相似度
            relevancy = SequenceMatcher(None, answer.lower(), ground_truth.lower()).ratio()
            relevancy_scores.append(relevancy)
            
            # Context Precision/Recall: 简化为上下文与标准答案的重叠度
            ctx_score = SequenceMatcher(None, context_text.lower(), ground_truth.lower()).ratio()
            precision_scores.append(ctx_score)
            recall_scores.append(ctx_score)
        
        return {
            "faithfulness": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0,
            "answer_relevancy": sum(relevancy_scores) / len(relevancy_scores) if relevancy_scores else 0,
            "context_precision": sum(precision_scores) / len(precision_scores) if precision_scores else 0,
            "context_recall": sum(recall_scores) / len(recall_scores) if recall_scores else 0,
        }
    
    def _generate_report(
        self,
        questions: List[str],
        ground_truths: List[str],
        answers: List[str],
        contexts_list: List[List[str]],
        ragas_result: Any,
        errors: List[Dict[str, str]],
        total_cases: int
    ) -> EvaluationReport:
        """生成评估报告"""
        evaluation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 提取各项指标的平均分
        # RAGAS 结果可能是 EvaluationResult 对象或字典
        import math
        
        def safe_get_metric(result, key, default=0.0):
            """安全获取指标值，处理 NaN"""
            try:
                val = None
                # 尝试字典方式访问
                if isinstance(result, dict):
                    val = result.get(key, default)
                # 尝试属性方式访问
                elif hasattr(result, key):
                    val = getattr(result, key)
                # 尝试 __getitem__ 方式访问
                elif hasattr(result, '__getitem__'):
                    val = result[key]
                
                if val is None:
                    return default
                
                float_val = float(val)
                # 检查是否是 NaN
                if math.isnan(float_val):
                    return default
                return float_val
            except (KeyError, TypeError, AttributeError, ValueError):
                pass
            return default
        
        avg_faithfulness = safe_get_metric(ragas_result, "faithfulness")
        avg_answer_relevancy = safe_get_metric(ragas_result, "answer_relevancy")
        avg_context_precision = safe_get_metric(ragas_result, "context_precision")
        avg_context_recall = safe_get_metric(ragas_result, "context_recall")
        
        # 计算综合得分（权重可调整）
        overall_score = (
            avg_faithfulness * 0.3 +
            avg_answer_relevancy * 0.3 +
            avg_context_precision * 0.2 +
            avg_context_recall * 0.2
        )
        
        # 构建详细结果
        details = []
        
        def safe_float(val, default=0.0):
            """安全转换为浮点数，处理 NaN"""
            try:
                f = float(val)
                return default if math.isnan(f) else f
            except (TypeError, ValueError):
                return default
        
        # 尝试获取每个问题的详细分数
        try:
            if hasattr(ragas_result, 'to_pandas'):
                df = ragas_result.to_pandas()
                for i in range(len(questions)):
                    if i < len(df):
                        detail = {
                            "question": questions[i],
                            "ground_truth": ground_truths[i],
                            "answer": answers[i],
                            "contexts": contexts_list[i],
                            "faithfulness": safe_float(df.iloc[i]["faithfulness"]),
                            "answer_relevancy": safe_float(df.iloc[i]["answer_relevancy"]),
                            "context_precision": safe_float(df.iloc[i]["context_precision"]),
                            "context_recall": safe_float(df.iloc[i]["context_recall"]),
                        }
                    else:
                        detail = {
                            "question": questions[i],
                            "ground_truth": ground_truths[i],
                            "answer": answers[i],
                            "contexts": contexts_list[i],
                            "faithfulness": avg_faithfulness,
                            "answer_relevancy": avg_answer_relevancy,
                            "context_precision": avg_context_precision,
                            "context_recall": avg_context_recall,
                        }
                    details.append(detail)
            else:
                # 简化评估没有详细分数，使用平均分
                for i in range(len(questions)):
                    details.append({
                        "question": questions[i],
                        "ground_truth": ground_truths[i],
                        "answer": answers[i],
                        "contexts": contexts_list[i],
                        "faithfulness": avg_faithfulness,
                        "answer_relevancy": avg_answer_relevancy,
                        "context_precision": avg_context_precision,
                        "context_recall": avg_context_recall,
                    })
        except Exception as e:
            logger.warning(f"Failed to extract detailed scores: {e}")
            for i in range(len(questions)):
                details.append({
                    "question": questions[i],
                    "ground_truth": ground_truths[i],
                    "answer": answers[i],
                    "contexts": contexts_list[i],
                    "faithfulness": avg_faithfulness,
                    "answer_relevancy": avg_answer_relevancy,
                    "context_precision": avg_context_precision,
                    "context_recall": avg_context_recall,
                })
        
        # 从详细结果重新计算平均分（更可靠）
        if details:
            n = len(details)
            recalc_faithfulness = sum(d.get("faithfulness", 0) for d in details) / n
            recalc_relevancy = sum(d.get("answer_relevancy", 0) for d in details) / n
            recalc_precision = sum(d.get("context_precision", 0) for d in details) / n
            recalc_recall = sum(d.get("context_recall", 0) for d in details) / n
            
            # 使用重新计算的平均分（如果 RAGAS 返回的是 0 或 NaN）
            if avg_faithfulness == 0:
                avg_faithfulness = recalc_faithfulness
            if avg_answer_relevancy == 0:
                avg_answer_relevancy = recalc_relevancy
            if avg_context_precision == 0:
                avg_context_precision = recalc_precision
            if avg_context_recall == 0:
                avg_context_recall = recalc_recall
            
            # 重新计算综合得分
            overall_score = (
                avg_faithfulness * 0.3 +
                avg_answer_relevancy * 0.3 +
                avg_context_precision * 0.2 +
                avg_context_recall * 0.2
            )
            
            logger.info(f"Recalculated averages: faithfulness={avg_faithfulness:.2%}, "
                       f"relevancy={avg_answer_relevancy:.2%}, precision={avg_context_precision:.2%}, "
                       f"recall={avg_context_recall:.2%}, overall={overall_score:.2%}")
        
        return EvaluationReport(
            evaluation_id=evaluation_id,
            timestamp=datetime.now().isoformat(),
            total_questions=total_cases,
            successful_questions=len(questions),
            failed_questions=len(errors),
            avg_faithfulness=avg_faithfulness,
            avg_answer_relevancy=avg_answer_relevancy,
            avg_context_precision=avg_context_precision,
            avg_context_recall=avg_context_recall,
            overall_score=overall_score,
            details=details,
            errors=errors
        )
    
    def _save_report(self, report: EvaluationReport):
        """保存评估报告到 JSON 文件"""
        import math
        
        def clean_nan_values(obj):
            """递归清理字典/列表中的 NaN 值"""
            if isinstance(obj, dict):
                return {k: clean_nan_values(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean_nan_values(item) for item in obj]
            elif isinstance(obj, float):
                if math.isnan(obj) or math.isinf(obj):
                    return 0.0
                return obj
            return obj
        
        filepath = os.path.join(RESULTS_DIR, f"evaluation_{report.evaluation_id}.json")
        # 清理 NaN 值后再保存
        clean_data = clean_nan_values(asdict(report))
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(clean_data, f, ensure_ascii=False, indent=2)
        logger.info(f"Report saved to {filepath}")
    
    def get_history(self, limit: int = 10) -> List[Dict]:
        """
        获取历史评估记录
        
        Args:
            limit: 返回的记录数量
        
        Returns:
            历史评估报告列表（按时间倒序）
        """
        import math
        
        def clean_nan_values(obj):
            """递归清理字典/列表中的 NaN 值"""
            if isinstance(obj, dict):
                return {k: clean_nan_values(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean_nan_values(item) for item in obj]
            elif isinstance(obj, float):
                if math.isnan(obj) or math.isinf(obj):
                    return 0.0
                return obj
            return obj
        
        results = []
        if os.path.exists(RESULTS_DIR):
            files = sorted(os.listdir(RESULTS_DIR), reverse=True)[:limit]
            for f in files:
                if f.startswith("evaluation_") and f.endswith(".json"):
                    filepath = os.path.join(RESULTS_DIR, f)
                    try:
                        with open(filepath, "r", encoding="utf-8") as file:
                            data = json.load(file)
                            # 清理 NaN 值以确保 JSON 序列化不会失败
                            cleaned_data = clean_nan_values(data)
                            results.append(cleaned_data)
                    except Exception as e:
                        logger.warning(f"Failed to load {f}: {e}")
        return results
    
    def get_report(self, evaluation_id: str) -> Optional[Dict]:
        """
        获取指定的评估报告
        
        Args:
            evaluation_id: 评估 ID
        
        Returns:
            评估报告字典，不存在则返回 None
        """
        import math
        
        def clean_nan_values(obj):
            """递归清理字典/列表中的 NaN 值"""
            if isinstance(obj, dict):
                return {k: clean_nan_values(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean_nan_values(item) for item in obj]
            elif isinstance(obj, float):
                if math.isnan(obj) or math.isinf(obj):
                    return 0.0
                return obj
            return obj
        
        filepath = os.path.join(RESULTS_DIR, f"evaluation_{evaluation_id}.json")
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                return clean_nan_values(data)
        return None
    
    def compare_reports(self, report_id_1: str, report_id_2: str) -> Dict:
        """
        对比两次评估结果
        
        Args:
            report_id_1: 第一次评估的 ID（作为基准）
            report_id_2: 第二次评估的 ID（作为对比）
        
        Returns:
            对比结果，包含各指标的变化
        """
        r1 = self.get_report(report_id_1)
        r2 = self.get_report(report_id_2)
        
        if not r1:
            raise ValueError(f"Report {report_id_1} not found")
        if not r2:
            raise ValueError(f"Report {report_id_2} not found")
        
        def calc_change(before: float, after: float) -> Dict:
            change = after - before
            change_percent = (change / before * 100) if before != 0 else 0
            return {
                "before": before,
                "after": after,
                "change": change,
                "change_percent": round(change_percent, 2),
                "improved": change > 0
            }
        
        return {
            "baseline": {
                "id": report_id_1,
                "timestamp": r1["timestamp"]
            },
            "comparison": {
                "id": report_id_2,
                "timestamp": r2["timestamp"]
            },
            "metrics": {
                "faithfulness": calc_change(r1["avg_faithfulness"], r2["avg_faithfulness"]),
                "answer_relevancy": calc_change(r1["avg_answer_relevancy"], r2["avg_answer_relevancy"]),
                "context_precision": calc_change(r1["avg_context_precision"], r2["avg_context_precision"]),
                "context_recall": calc_change(r1["avg_context_recall"], r2["avg_context_recall"]),
                "overall_score": calc_change(r1["overall_score"], r2["overall_score"]),
            }
        }

