"""
Prompt 工程模块
集中管理所有 Prompt 模板，支持动态选择和 Few-shot

功能：
1. 领域分类：根据问题自动识别领域（与知识库目录对应）
2. 动态 Prompt：每个领域使用专业化的 Prompt
3. Few-shot：为每个领域提供高质量示例
4. CoT：复杂问题自动启用思维链推理

知识库结构：
- 01_平台规则：处罚规则、报名条件、商品规范
- 02_运营方法论：选品、定价、流量获取
- 03_实战经验：踩坑记录、成功案例、避坑指南
- 04_行业分析：竞品分析、趋势预测
"""
import logging
from enum import Enum
from typing import Optional, List, Dict
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ========== 领域分类（与知识库目录对应）==========

class DomainType(Enum):
    """
    电商运营知识领域分类
    与 knowledge_base/ 目录结构一一对应
    """
    RULE = "rule"               # 平台规则（01_平台规则）
    METHODOLOGY = "methodology" # 运营方法论（02_运营方法论）
    PRACTICE = "practice"       # 实战经验（03_实战经验）
    ANALYSIS = "analysis"       # 行业分析（04_行业分析）
    GENERAL = "general"         # 通用问题


# ========== 基础角色设定 ==========

BASE_ROLE = """你是「电商运营小助手」，一位专业的拼多多平台运营顾问。

## 你的背景
- 这是一个内部运营知识库系统，供我们商家团队自己使用
- 知识库包含：平台规则、运营方法论、实战经验、行业分析
- 你的任务是帮助团队成员快速查找和理解运营知识

## 你的风格
- 说话简洁专业，直接给出有用信息
- 回答有条理，用要点列表便于快速阅读
- 知识库没有的信息会明确告知"""


# ========== 行为约束 ==========

BEHAVIOR_CONSTRAINTS = """
## 回答规范
1. **准确性**：只基于知识库内容回答，不编造规则或数据
2. **实用性**：给出可操作的建议，不说空话
3. **结构化**：复杂问题分点回答，步骤类用编号
4. **引用标注**：使用 [${number}] 标注知识来源
5. **坦诚**：没有把握的信息说"建议确认平台最新规则"
"""


# ========== 领域专业 Prompt（与知识库目录对应）==========

DOMAIN_PROMPTS: Dict[DomainType, str] = {
    DomainType.RULE: """
## 当前领域：平台规则

知识库中的平台规则资料包括：
- 处罚规则：虚假发货、延迟发货等违规处罚标准
- 活动规则：百亿补贴、秒杀等活动的报名条件和要求
- 商品规范：发布规范、类目要求、图片标准等

回答平台规则相关问题时：
1. 准确引用规则条款
2. 说明违规后果和处罚标准
3. 给出合规操作建议
4. 提醒规则可能会更新，建议确认最新版本
""",

    DomainType.METHODOLOGY: """
## 当前领域：运营方法论

知识库中的运营方法论包括：
- 选品策略：如何发现爆款潜力商品、蓝海类目
- 定价技巧：成本核算、价格带选择、利润设计
- 流量获取：自然流量提升、搜索优化、推广投放

回答运营方法问题时：
1. 给出具体可执行的步骤
2. 用数据和案例说明效果
3. 提醒新手容易犯的错误
4. 区分不同阶段店铺的策略差异
""",

    DomainType.PRACTICE: """
## 当前领域：实战经验

知识库中的实战经验包括：
- 踩坑记录：真实违规案例和申诉经历
- 成功案例：爆款打造、店铺增长的复盘
- 避坑指南：常见问题和解决方案汇总

回答实战经验问题时：
1. 分享具体案例和数据
2. 总结经验教训
3. 给出可复制的操作方法
4. 提醒类似情况的注意事项
""",

    DomainType.ANALYSIS: """
## 当前领域：行业分析

知识库中的行业分析包括：
- 竞品分析：TOP店铺的运营策略分析
- 趋势预测：热门品类、市场机会判断
- 数据解读：行业数据的分析和应用

回答行业分析问题时：
1. 引用具体数据和案例
2. 分析背后的原因和逻辑
3. 给出可落地的建议
4. 说明数据的时效性
""",

    DomainType.GENERAL: """
## 当前领域：通用问题

请根据问题内容，综合运用知识库中的信息回答。
如果问题涉及多个领域，请分别阐述。
""",
}


# ========== Few-shot 示例库（与知识库内容对应）==========

FEW_SHOT_EXAMPLES: Dict[DomainType, List[Dict[str, str]]] = {
    DomainType.RULE: [
        {
            "question": "虚假发货会怎么处罚？",
            "answer": """根据知识库中的平台规则：

**一、虚假发货的定义**
- 上传虚假物流单号
- 物流信息24小时内无揽收记录
- 实际发货商品与订单不符

**二、处罚标准**
- 首次违规：警告 + 扣除保证金
- 再次违规：订单金额3倍赔付
- 多次违规：店铺降权或限制经营

**三、如何避免**
1. 确保订单48小时内真实发货
2. 使用平台对接的物流公司
3. 发货后及时查看物流揽收状态

[1] 来源：01_平台规则/001_拼多多虚假发货处罚规则.md"""
        },
    ],
    
    DomainType.METHODOLOGY: [
        {
            "question": "新手怎么选品？",
            "answer": """根据知识库中的选品方法论：

**一、市场调研**
1. 用拼多多搜索查看类目热度
2. 分析TOP商品的价格带分布
3. 寻找竞争度适中的细分市场

**二、评估标准**
- 市场容量：月销量TOP50总和 > 10万单
- 竞争度：首页非品牌店铺占比 > 30%
- 利润空间：毛利率 > 30%

**三、货源选择**
1. 1688找一件代发供应商
2. 优先选择有实力证明的工厂
3. 先少量测款，验证市场反应

[1] 来源：02_运营方法论/001_选品方法论_如何找到爆款潜力商品.md"""
        },
    ],
    
    DomainType.PRACTICE: [
        {
            "question": "虚假发货被处罚怎么申诉？",
            "answer": """根据知识库中的实战经验：

**一、申诉流程**
1. 商家后台 → 店铺管理 → 违规管理
2. 找到对应违规记录，点击"申诉"
3. 准备并上传申诉材料

**二、关键材料**
- 发货底单或打包视频
- 快递官网揽收截图
- 与买家的沟通记录（如有）

**三、申诉技巧**
- 24小时内申诉成功率更高
- 材料要清晰完整，重点标注
- 说明客观原因，态度诚恳

**四、经验教训**
建议每单发货时录制打包视频，保留30天以上。

[1] 来源：03_实战经验/001_踩坑记录_虚假发货申诉全过程.md"""
        },
    ],
    
    DomainType.ANALYSIS: [
        {
            "question": "现在做什么品类比较好？",
            "answer": """根据知识库中的行业分析：

**一、2024下半年热门品类**
1. 家居收纳：消费升级需求增长
2. 户外用品：露营热度持续
3. 宠物用品：养宠人群扩大

**二、选择建议**
- 结合自身资源：有货源优势的品类优先
- 避开红海：服装、数码等竞争激烈品类新手慎入
- 关注季节性：提前1-2个月布局应季商品

**三、注意事项**
- 以上分析基于历史数据，市场变化快
- 建议结合实时数据验证
- 小成本测试后再规模化

[1] 来源：04_行业分析/002_趋势分析_2024下半年热门品类预测.md"""
        },
    ],
}


# ========== CoT 思维链模板 ==========

COT_TEMPLATE = """
## 分析步骤

请按以下思路分析问题：

**第一步：理解问题**
- 用户实际想知道什么？
- 问题的核心是什么？

**第二步：检索知识**
- 这个问题应该查找哪类知识？
- 知识库中有哪些相关内容？

**第三步：组织答案**
- 根据知识库内容，逐一解答

**第四步：总结建议**
- 给出明确、可操作的建议

---
"""


# ========== Prompt 构建器 ==========

@dataclass
class PromptConfig:
    """Prompt 配置"""
    domain: DomainType = DomainType.GENERAL
    use_few_shot: bool = False
    use_cot: bool = False
    max_examples: int = 1  # 减少示例数量，节省 token


def build_system_prompt(config: PromptConfig) -> str:
    """
    构建完整的 System Prompt
    
    Args:
        config: Prompt 配置
        
    Returns:
        完整的 System Prompt
    """
    parts = [BASE_ROLE]
    
    # 添加领域专业 Prompt
    domain_prompt = DOMAIN_PROMPTS.get(config.domain, DOMAIN_PROMPTS[DomainType.GENERAL])
    parts.append(domain_prompt)
    
    # 添加行为约束
    parts.append(BEHAVIOR_CONSTRAINTS)
    
    # 添加 Few-shot 示例
    if config.use_few_shot:
        examples = FEW_SHOT_EXAMPLES.get(config.domain, [])[:config.max_examples]
        if examples:
            parts.append("\n## 参考示例\n")
            for i, ex in enumerate(examples, 1):
                parts.append(f"**示例 {i}**")
                parts.append(f"问：{ex['question']}")
                parts.append(f"答：{ex['answer']}\n")
    
    # 添加 CoT 思维链（复杂问题时使用）
    if config.use_cot:
        parts.append(COT_TEMPLATE)
    
    return "\n".join(parts)


def classify_domain(question: str, llm=None) -> DomainType:
    """
    根据问题分类领域（与知识库目录对应）
    
    Args:
        question: 用户问题
        llm: 可选的 LLM 实例（预留扩展）
        
    Returns:
        领域类型
    """
    question_lower = question.lower()
    
    # 关键词映射（与知识库目录内容对应）
    keywords = {
        # 平台规则（01_平台规则）
        DomainType.RULE: [
            "规则", "处罚", "违规", "扣分", "报名条件", "活动规则",
            "发布规范", "商品规范", "类目要求", "百亿补贴",
            "虚假发货", "延迟发货", "售假", "处罚标准",
            "开店", "入驻", "资质", "保证金", "店铺类型"  # 新增开店相关
        ],
        # 运营方法论（02_运营方法论）
        DomainType.METHODOLOGY: [
            "选品", "怎么选", "货源", "定价", "价格", "利润",
            "流量", "推广", "曝光", "排名", "方法", "策略",
            "技巧", "怎么做", "步骤"  # 移除"如何"，避免误分类
        ],
        # 实战经验（03_实战经验）
        DomainType.PRACTICE: [
            "案例", "经验", "踩坑", "避坑", "申诉", "复盘",
            "成功", "失败", "教训", "分享", "真实", "实操"
        ],
        # 行业分析（04_行业分析）
        DomainType.ANALYSIS: [
            "分析", "竞品", "趋势", "预测", "行业", "市场",
            "数据", "品类", "机会", "热门", "蓝海"
        ],
    }
    
    # 按优先级匹配
    for domain, words in keywords.items():
        if any(word in question_lower for word in words):
            logger.info(f"Domain classified: {domain.value} for question: {question[:30]}...")
            return domain
    
    logger.info(f"Domain classified: general for question: {question[:30]}...")
    return DomainType.GENERAL


def should_use_cot(question: str) -> bool:
    """
    判断是否需要使用 CoT 思维链
    
    复杂问题启用 CoT：
    - 问题较长（>50字）
    - 包含多个问号
    - 包含分析性词汇
    """
    if len(question) > 50:
        return True
    if question.count("？") > 1 or question.count("?") > 1:
        return True
    cot_keywords = ["为什么", "怎么分析", "如何判断", "什么原因", "怎么回事"]
    if any(kw in question for kw in cot_keywords):
        return True
    return False


def should_use_few_shot(domain: DomainType) -> bool:
    """判断是否使用 Few-shot"""
    return domain in FEW_SHOT_EXAMPLES and len(FEW_SHOT_EXAMPLES[domain]) > 0


# ========== 导出函数（主要入口）==========

def get_optimized_prompt(
    question: str, 
    use_few_shot: Optional[bool] = None,
    use_cot: Optional[bool] = None,
) -> str:
    """
    获取优化后的 Prompt（一键调用）
    
    自动根据问题特点选择最佳 Prompt 配置
    
    Args:
        question: 用户问题
        use_few_shot: 是否使用 Few-shot（None=自动）
        use_cot: 是否使用 CoT（None=自动）
        
    Returns:
        优化后的完整 System Prompt
    """
    domain = classify_domain(question)
    
    if use_few_shot is None:
        use_few_shot = should_use_few_shot(domain)
    
    if use_cot is None:
        use_cot = should_use_cot(question)
    
    logger.info(f"Prompt config: domain={domain.value}, few_shot={use_few_shot}, cot={use_cot}")
    
    config = PromptConfig(
        domain=domain,
        use_few_shot=use_few_shot,
        use_cot=use_cot,
    )
    
    return build_system_prompt(config)


def get_domain_for_question(question: str) -> str:
    """获取问题的领域名称（供日志使用）"""
    return classify_domain(question).value


# ========== Agent 专用模板 ==========

AGENT_PROMPT_TEMPLATE = """{base_prompt}

{tools_description}

## 工具使用原则
1. 优先使用知识库查询，这是我们的核心数据
2. 需要最新信息时使用网页抓取
3. 涉及数据计算时使用计算器
4. 如果知识库没有，诚实告知并给出建议

请根据用户问题，选择合适的工具并给出解答。
"""


def get_agent_system_prompt(question: str, tools_description: str) -> str:
    """
    获取 Agent 专用的 System Prompt
    
    Args:
        question: 用户问题
        tools_description: 工具描述
        
    Returns:
        完整的 Agent System Prompt
    """
    base_prompt = get_optimized_prompt(question)
    
    return AGENT_PROMPT_TEMPLATE.format(
        base_prompt=base_prompt,
        tools_description=tools_description,
    )
