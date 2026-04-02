"""
评估报告生成器
生成 HTML 格式的可视化评估报告
"""
import os
from datetime import datetime
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")


class EvaluationReporter:
    """评估报告生成器"""
    
    def __init__(self):
        os.makedirs(REPORTS_DIR, exist_ok=True)
    
    def generate_html_report(self, report_data: Dict[str, Any]) -> str:
        """
        生成 HTML 格式的评估报告
        
        Args:
            report_data: 评估报告数据（EvaluationReport 的字典形式）
        
        Returns:
            HTML 文件的绝对路径
        """
        html_content = self._build_html(report_data)
        
        filename = f"report_{report_data['evaluation_id']}.html"
        filepath = os.path.join(REPORTS_DIR, filename)
        
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html_content)
        
        logger.info(f"HTML report generated: {filepath}")
        return filepath
    
    def _build_html(self, data: Dict[str, Any]) -> str:
        """构建 HTML 内容"""
        # 计算评级
        score = data["overall_score"]
        if score >= 0.8:
            grade, grade_color, grade_bg = "优秀", "#059669", "#d1fae5"
        elif score >= 0.6:
            grade, grade_color, grade_bg = "良好", "#2563eb", "#dbeafe"
        elif score >= 0.4:
            grade, grade_color, grade_bg = "及格", "#d97706", "#fef3c7"
        else:
            grade, grade_color, grade_bg = "需改进", "#dc2626", "#fee2e2"
        
        # 生成详细结果表格行
        detail_rows = ""
        for i, detail in enumerate(data.get("details", []), 1):
            # 安全获取分数，处理可能的 NaN 或缺失值
            def safe_score(val):
                try:
                    import math
                    f = float(val) if val is not None else 0.0
                    return 0.0 if math.isnan(f) else f
                except (TypeError, ValueError):
                    return 0.0
            
            faith = safe_score(detail.get('faithfulness', 0))
            relevancy = safe_score(detail.get('answer_relevancy', 0))
            precision = safe_score(detail.get('context_precision', 0))
            recall = safe_score(detail.get('context_recall', 0))
            
            # 计算单项平均分
            item_avg = (faith + relevancy + precision + recall) / 4
            
            detail_rows += f"""
            <tr class="detail-row" onclick="toggleDetail({i})">
                <td class="text-center">{i}</td>
                <td class="question-cell" title="{detail['question']}">{detail['question'][:50]}{'...' if len(detail['question']) > 50 else ''}</td>
                <td class="text-center">{self._score_badge(faith)}</td>
                <td class="text-center">{self._score_badge(relevancy)}</td>
                <td class="text-center">{self._score_badge(precision)}</td>
                <td class="text-center">{self._score_badge(recall)}</td>
                <td class="text-center">{self._score_badge(item_avg)}</td>
            </tr>
            <tr class="detail-expand" id="detail-{i}" style="display:none;">
                <td colspan="7">
                    <div class="detail-content">
                        <div class="detail-section">
                            <strong>📝 问题：</strong>
                            <p>{detail['question']}</p>
                        </div>
                        <div class="detail-section">
                            <strong>✅ 标准答案：</strong>
                            <p>{detail['ground_truth']}</p>
                        </div>
                        <div class="detail-section">
                            <strong>🤖 系统回答：</strong>
                            <p>{detail['answer'][:500]}{'...' if len(detail.get('answer', '')) > 500 else ''}</p>
                        </div>
                        <div class="detail-section">
                            <strong>📚 检索上下文：</strong>
                            <p class="context-text">{' | '.join(detail.get('contexts', []))[:300]}...</p>
                        </div>
                    </div>
                </td>
            </tr>
            """
        
        # 生成错误信息行
        error_rows = ""
        errors = data.get("errors", [])
        if errors:
            for err in errors:
                error_rows += f"""
                <tr class="error-row">
                    <td>{err.get('question', 'Unknown')[:50]}</td>
                    <td class="error-text">{err.get('error', 'Unknown error')}</td>
                </tr>
                """
        
        # 格式化时间
        timestamp = data.get("timestamp", "")
        if timestamp:
            try:
                dt = datetime.fromisoformat(timestamp)
                formatted_time = dt.strftime("%Y年%m月%d日 %H:%M:%S")
            except:
                formatted_time = timestamp
        else:
            formatted_time = "未知"
        
        html = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG 系统评估报告 - {data.get('evaluation_id', 'Unknown')}</title>
    <style>
        :root {{
            --primary: #6366f1;
            --primary-dark: #4f46e5;
            --success: #059669;
            --warning: #d97706;
            --danger: #dc2626;
            --gray-50: #f9fafb;
            --gray-100: #f3f4f6;
            --gray-200: #e5e7eb;
            --gray-300: #d1d5db;
            --gray-500: #6b7280;
            --gray-700: #374151;
            --gray-900: #111827;
        }}
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 40px 20px;
            line-height: 1.6;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
        }}
        
        .card {{
            background: white;
            border-radius: 16px;
            padding: 28px 32px;
            margin-bottom: 24px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.12);
        }}
        
        /* Header */
        .header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }}
        
        .header h1 {{
            font-size: 26px;
            color: var(--gray-900);
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        
        .header .meta {{
            color: var(--gray-500);
            font-size: 14px;
        }}
        
        .header .meta span {{
            margin-right: 16px;
        }}
        
        /* Score Card */
        .score-card {{
            text-align: center;
            background: linear-gradient(135deg, {grade_bg} 0%, white 100%);
        }}
        
        .overall-score {{
            font-size: 80px;
            font-weight: 800;
            color: {grade_color};
            line-height: 1;
        }}
        
        .grade {{
            font-size: 24px;
            color: {grade_color};
            margin-top: 8px;
            font-weight: 600;
        }}
        
        .score-desc {{
            color: var(--gray-500);
            margin-top: 12px;
            font-size: 14px;
        }}
        
        /* Metrics Grid */
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
            gap: 20px;
            margin-bottom: 24px;
        }}
        
        .metric-card {{
            background: white;
            border-radius: 12px;
            padding: 24px;
            box-shadow: 0 4px 20px rgba(0,0,0,0.08);
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        
        .metric-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 30px rgba(0,0,0,0.12);
        }}
        
        .metric-card h3 {{
            font-size: 14px;
            color: var(--gray-500);
            margin-bottom: 8px;
            font-weight: 500;
        }}
        
        .metric-card .value {{
            font-size: 36px;
            font-weight: 700;
            color: var(--gray-900);
        }}
        
        .metric-card .desc {{
            color: var(--gray-500);
            font-size: 12px;
            margin-top: 4px;
        }}
        
        .metric-card .bar {{
            height: 8px;
            background: var(--gray-200);
            border-radius: 4px;
            margin-top: 16px;
            overflow: hidden;
        }}
        
        .metric-card .bar-fill {{
            height: 100%;
            border-radius: 4px;
            transition: width 0.8s ease;
        }}
        
        /* Details Table */
        .details-card h2 {{
            font-size: 20px;
            color: var(--gray-900);
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        
        th, td {{
            padding: 14px 12px;
            text-align: left;
            border-bottom: 1px solid var(--gray-200);
        }}
        
        th {{
            background: var(--gray-50);
            font-weight: 600;
            color: var(--gray-700);
            font-size: 13px;
            position: sticky;
            top: 0;
        }}
        
        .text-center {{
            text-align: center;
        }}
        
        .detail-row {{
            cursor: pointer;
            transition: background 0.2s;
        }}
        
        .detail-row:hover {{
            background: var(--gray-50);
        }}
        
        .question-cell {{
            max-width: 280px;
        }}
        
        .detail-expand {{
            background: var(--gray-50);
        }}
        
        .detail-content {{
            padding: 16px;
        }}
        
        .detail-section {{
            margin-bottom: 16px;
        }}
        
        .detail-section strong {{
            color: var(--gray-700);
            display: block;
            margin-bottom: 4px;
        }}
        
        .detail-section p {{
            color: var(--gray-600);
            background: white;
            padding: 12px;
            border-radius: 8px;
            border: 1px solid var(--gray-200);
        }}
        
        .context-text {{
            font-size: 13px;
            color: var(--gray-500);
        }}
        
        /* Badges */
        .badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 600;
        }}
        
        .badge-green {{ background: #dcfce7; color: #166534; }}
        .badge-blue {{ background: #dbeafe; color: #1e40af; }}
        .badge-yellow {{ background: #fef3c7; color: #92400e; }}
        .badge-red {{ background: #fee2e2; color: #991b1b; }}
        
        /* Stats Summary */
        .stats-summary {{
            display: flex;
            gap: 24px;
            margin-top: 16px;
            flex-wrap: wrap;
        }}
        
        .stat-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        
        .stat-item .stat-value {{
            font-size: 20px;
            font-weight: 700;
            color: var(--gray-900);
        }}
        
        .stat-item .stat-label {{
            color: var(--gray-500);
            font-size: 14px;
        }}
        
        /* Error Section */
        .error-section {{
            margin-top: 24px;
        }}
        
        .error-section h3 {{
            color: var(--danger);
            margin-bottom: 12px;
            font-size: 16px;
        }}
        
        .error-row td {{
            background: #fef2f2;
        }}
        
        .error-text {{
            color: var(--danger);
            font-size: 13px;
        }}
        
        /* Footer */
        .footer {{
            text-align: center;
            color: rgba(255,255,255,0.7);
            font-size: 13px;
            margin-top: 20px;
        }}
        
        @media (max-width: 768px) {{
            .header {{
                flex-direction: column;
                align-items: flex-start;
            }}
            
            .overall-score {{
                font-size: 56px;
            }}
            
            .metrics-grid {{
                grid-template-columns: 1fr;
            }}
            
            th, td {{
                padding: 10px 8px;
                font-size: 13px;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <!-- Header -->
        <div class="card header">
            <div>
                <h1>📊 RAG 系统评估报告</h1>
                <p class="meta">
                    <span>🆔 评估ID: {data.get('evaluation_id', 'Unknown')}</span>
                    <span>🕐 {formatted_time}</span>
                </p>
            </div>
            <div class="stats-summary">
                <div class="stat-item">
                    <span class="stat-value">{data.get('total_questions', 0)}</span>
                    <span class="stat-label">总测试数</span>
                </div>
                <div class="stat-item">
                    <span class="stat-value" style="color:var(--success)">{data.get('successful_questions', 0)}</span>
                    <span class="stat-label">成功</span>
                </div>
                <div class="stat-item">
                    <span class="stat-value" style="color:var(--danger)">{data.get('failed_questions', 0)}</span>
                    <span class="stat-label">失败</span>
                </div>
            </div>
        </div>
        
        <!-- Score Card -->
        <div class="card score-card">
            <div class="overall-score">{score:.0%}</div>
            <div class="grade">综合评级：{grade}</div>
            <p class="score-desc">基于 RAGAS 框架的 RAG 系统质量评估</p>
        </div>
        
        <!-- Metrics Grid -->
        <div class="metrics-grid">
            <div class="metric-card">
                <h3>🎯 忠实度 Faithfulness</h3>
                <div class="value">{data.get('avg_faithfulness', 0):.0%}</div>
                <p class="desc">回答是否基于检索内容，避免幻觉</p>
                <div class="bar">
                    <div class="bar-fill" style="width:{data.get('avg_faithfulness', 0)*100}%;background:linear-gradient(90deg, #10b981, #059669);"></div>
                </div>
            </div>
            <div class="metric-card">
                <h3>💬 答案相关性 Answer Relevancy</h3>
                <div class="value">{data.get('avg_answer_relevancy', 0):.0%}</div>
                <p class="desc">回答与用户问题的相关程度</p>
                <div class="bar">
                    <div class="bar-fill" style="width:{data.get('avg_answer_relevancy', 0)*100}%;background:linear-gradient(90deg, #3b82f6, #2563eb);"></div>
                </div>
            </div>
            <div class="metric-card">
                <h3>📍 上下文精确度 Context Precision</h3>
                <div class="value">{data.get('avg_context_precision', 0):.0%}</div>
                <p class="desc">检索结果中相关内容的排序质量</p>
                <div class="bar">
                    <div class="bar-fill" style="width:{data.get('avg_context_precision', 0)*100}%;background:linear-gradient(90deg, #8b5cf6, #7c3aed);"></div>
                </div>
            </div>
            <div class="metric-card">
                <h3>📚 上下文召回率 Context Recall</h3>
                <div class="value">{data.get('avg_context_recall', 0):.0%}</div>
                <p class="desc">是否检索到所有相关的内容</p>
                <div class="bar">
                    <div class="bar-fill" style="width:{data.get('avg_context_recall', 0)*100}%;background:linear-gradient(90deg, #f59e0b, #d97706);"></div>
                </div>
            </div>
        </div>
        
        <!-- Details Table -->
        <div class="card details-card">
            <h2>📋 详细评估结果 <span style="font-weight:400;font-size:14px;color:var(--gray-500)">（点击行展开详情）</span></h2>
            <table>
                <thead>
                    <tr>
                        <th class="text-center" style="width:50px">#</th>
                        <th>问题</th>
                        <th class="text-center" style="width:90px">忠实度</th>
                        <th class="text-center" style="width:90px">相关性</th>
                        <th class="text-center" style="width:90px">精确度</th>
                        <th class="text-center" style="width:90px">召回率</th>
                        <th class="text-center" style="width:90px">综合</th>
                    </tr>
                </thead>
                <tbody>
                    {detail_rows}
                </tbody>
            </table>
            
            {"<div class='error-section'><h3>⚠️ 评估失败的问题</h3><table><thead><tr><th>问题</th><th>错误信息</th></tr></thead><tbody>" + error_rows + "</tbody></table></div>" if error_rows else ""}
        </div>
        
        <!-- Footer -->
        <div class="footer">
            <p>电商运营知识库 RAG 系统 · 基于 RAGAS 框架评估 · {datetime.now().strftime("%Y")}</p>
        </div>
    </div>
    
    <script>
        function toggleDetail(id) {{
            const row = document.getElementById('detail-' + id);
            if (row.style.display === 'none') {{
                row.style.display = 'table-row';
            }} else {{
                row.style.display = 'none';
            }}
        }}
    </script>
</body>
</html>
"""
        return html
    
    def _score_badge(self, score: float) -> str:
        """根据分数生成徽章 HTML"""
        if score >= 0.8:
            badge_class = "badge-green"
        elif score >= 0.6:
            badge_class = "badge-blue"
        elif score >= 0.4:
            badge_class = "badge-yellow"
        else:
            badge_class = "badge-red"
        return f'<span class="badge {badge_class}">{score:.0%}</span>'
    
    def list_reports(self) -> list:
        """列出所有已生成的 HTML 报告"""
        reports = []
        if os.path.exists(REPORTS_DIR):
            for f in sorted(os.listdir(REPORTS_DIR), reverse=True):
                if f.startswith("report_") and f.endswith(".html"):
                    filepath = os.path.join(REPORTS_DIR, f)
                    reports.append({
                        "filename": f,
                        "path": filepath,
                        "evaluation_id": f.replace("report_", "").replace(".html", ""),
                        "created_at": datetime.fromtimestamp(os.path.getctime(filepath)).isoformat()
                    })
        return reports

