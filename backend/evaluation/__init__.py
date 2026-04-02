"""
RAG 评估模块

提供基于 RAGAS 框架的 RAG 系统评估功能：
- 评估数据集管理
- 自动化评估
- HTML 报告生成
- 历史对比

主要指标：
- Faithfulness（忠实度）：回答是否基于检索内容
- Answer Relevancy（答案相关性）：回答与问题的相关程度
- Context Precision（上下文精确度）：检索结果的排序质量
- Context Recall（上下文召回率）：是否检索到所有相关内容
"""
from .dataset import EvaluationDataset, TestCase
from .ragas_evaluator import RAGASEvaluator, EvaluationReport
from .report import EvaluationReporter

__all__ = [
    "EvaluationDataset",
    "TestCase",
    "RAGASEvaluator",
    "EvaluationReport",
    "EvaluationReporter",
]

