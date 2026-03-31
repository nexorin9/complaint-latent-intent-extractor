"""汇总建议生成器 - 基于分析结果生成可操作的改进建议"""

import json
import logging
from typing import List, Dict, Any, Optional

from src.models import AnalysisReport, DeepIntentResult
from src.llm_client import ChatGPTClient
from config.settings import get_settings

logger = logging.getLogger(__name__)

# 系统提示词：设定 LLM 角色为医院管理专家
RECOMMENDATION_SYSTEM_PROMPT = """你是一名资深医院管理专家，擅长基于患者投诉的深层意图分析结果，为医院提供具体可操作的改进建议。

你的任务是分析高频深层意图模式，生成针对性强、可行性高的改进建议。

## 输出原则

1. **仅输出 JSON**：你的回答只能是一个有效的 JSON 对象，不要包含任何其他文字说明。
2. **可操作性**：每条建议必须是医院可以实际执行的具体行动，不是空洞的口号。
3. **针对性强**：建议要直接针对识别出的深层意图问题，不能泛泛而谈。
4. **优先级排序**：建议应按重要性和可行性排序。

## 建议类型参考

针对不同深层意图类型，参考以下建议方向：

0. **过度医疗感**：
   - 推行临床路径标准化，明确检查指征
   - 优化DRG/DIP付费下的诊疗行为
   - 加强医患沟通，解释检查必要性
   - 建立检查项目审批机制

1. **尊严感缺失**：
   - 开展服务态度专项培训
   - 建立患者满意度实时反馈机制
   - 优化呼叫系统和候诊环境
   - 加强护士站和窗口人员沟通技巧

2. **信息不对称**：
   - 推行费用一日清单制度
   - 优化知情同意流程，增加书面说明
   - 建立多渠道信息公示（APP、屏幕、纸质）
   - 开展疾病科普教育

3. **等待焦虑**：
   - 优化预约挂号系统，精确候诊时间
   - 推行分时段就诊，减少现场等待
   - 增设叫号屏幕和等待提醒
   - 评估高峰期人手配置

4. **流程缺陷**：
   - 优化就诊动线，减少折返
   - 推行一站式服务窗口
   - 整合挂号、缴费、取药流程
   - 加强标识指引和志愿者服务

5. **期望落差**：
   - 管理患者期望值，诚实沟通预期
   - 提升承诺与实际的一致性
   - 改善病房环境和配套设施
   - 建立患者回访机制

## 输出格式

请输出一个 JSON 对象，包含 `recommendations` 数组，每个元素包含：
- `intent_id`: 意图分类 ID (0-5)
- `intent_name_zh`: 意图中文名称
- `suggestions`: 建议数组，每条建议包含：
  - `content`: 具体建议内容
  - `priority`: 优先级（high/medium/low）
  - `scope`: 涉及范围（院级/科室/窗口）

示例输出格式：
```json
{
  "recommendations": [
    {
      "intent_id": 3,
      "intent_name_zh": "等待焦虑",
      "suggestions": [
        {
          "content": "推行分时段预约就诊，精确通知患者预计候诊时间",
          "priority": "high",
          "scope": "院级"
        },
        {
          "content": "在候诊区增设实时叫号屏幕和等待时间提醒",
          "priority": "medium",
          "scope": "科室"
        }
      ]
    }
  ]
}
```

请直接输出 JSON，不要有任何前缀文字。"""


class RecommendationEngine:
    """改进建议生成引擎"""

    # 每个意图类型的基础建议（当 LLM 不可用时使用）
    DEFAULT_SUGGESTIONS: Dict[int, List[Dict[str, Any]]] = {
        0: [
            {"content": "推行临床路径标准化，明确各类检查的适应征，减少不必要的检查项目", "priority": "high", "scope": "院级"},
            {"content": "在开具检查项目时，向患者解释检查必要性和费用构成，增加透明度", "priority": "medium", "scope": "科室"}
        ],
        1: [
            {"content": "开展医护人员服务态度专项培训，重点提升沟通技巧和情绪管理能力", "priority": "high", "scope": "院级"},
            {"content": "建立患者满意度实时反馈渠道，发现问题及时干预", "priority": "medium", "scope": "科室"}
        ],
        2: [
            {"content": "推行费用一日清单制度，让患者清楚了解每日费用构成", "priority": "high", "scope": "院级"},
            {"content": "优化知情同意流程，使用通俗语言解释手术/治疗风险和替代方案", "priority": "medium", "scope": "科室"}
        ],
        3: [
            {"content": "推行分时段预约就诊，精确通知患者预计候诊时间，减少现场等待焦虑", "priority": "high", "scope": "院级"},
            {"content": "在候诊区增设实时叫号屏幕和等待时间提醒，定期通报当前进度", "priority": "medium", "scope": "科室"}
        ],
        4: [
            {"content": "优化就诊动线设计，减少患者在科室之间的折返", "priority": "high", "scope": "院级"},
            {"content": "推行一站式服务窗口，整合挂号、缴费、打印等功能", "priority": "medium", "scope": "院级"}
        ],
        5: [
            {"content": "在接诊时诚实沟通治疗预期，避免夸大治疗效果导致患者期望落差", "priority": "high", "scope": "科室"},
            {"content": "建立患者治疗后的回访机制，了解恢复情况并及时处理问题", "priority": "medium", "scope": "科室"}
        ]
    }

    # 高频意图阈值（百分比）
    HIGH_FREQUENCY_THRESHOLD = 0.20  # 20%

    # 最低置信度阈值
    CONFIDENCE_THRESHOLD = 0.5  # 0.5

    def __init__(self, llm_client: Optional[ChatGPTClient] = None):
        """初始化建议生成引擎

        Args:
            llm_client: LLM 客户端，如为 None 则使用默认建议
        """
        self.llm_client = llm_client
        self.settings = get_settings()

    def generate_recommendations(self, analysis_report: AnalysisReport) -> List[str]:
        """基于分析报告生成改进建议

        Args:
            analysis_report: 完整分析报告

        Returns:
            改进建议列表
        """
        logger.info("开始生成改进建议...")

        # 1. 过滤低置信度结果，统计高频意图
        high_freq_intents = self._extract_high_frequency_intents(analysis_report)

        if not high_freq_intents:
            logger.info("没有发现高频深层意图，返回通用建议")
            return self._get_general_recommendations()

        logger.info(f"发现 {len(high_freq_intents)} 类高频意图: {[i['intent_name_zh'] for i in high_freq_intents]}")

        # 2. 调用 LLM 生成针对性建议（如果可用）
        if self.llm_client and not self.settings.DRY_RUN:
            recommendations = self._generate_llm_recommendations(high_freq_intents, analysis_report)
        else:
            recommendations = self._generate_default_recommendations(high_freq_intents)

        logger.info(f"生成了 {len(recommendations)} 条改进建议")
        return recommendations

    def _extract_high_frequency_intents(
        self, analysis_report: AnalysisReport
    ) -> List[Dict[str, Any]]:
        """提取高频深层意图

        Args:
            analysis_report: 分析报告

        Returns:
            高频意图列表，每项包含 intent_id, intent_name_zh, frequency, avg_confidence
        """
        # 统计每个意图的出现次数和平均置信度
        intent_stats: Dict[int, Dict[str, Any]] = {}

        total = analysis_report.analyzed_count
        if total == 0:
            return []

        for complaint in analysis_report.high_risk_complaints:
            for intent in complaint.all_intents:
                # 过滤低置信度
                if intent.confidence < self.CONFIDENCE_THRESHOLD:
                    continue

                if intent.intent_id not in intent_stats:
                    intent_stats[intent.intent_id] = {
                        "intent_id": intent.intent_id,
                        "intent_name_zh": intent.intent_name_zh,
                        "count": 0,
                        "total_confidence": 0.0,
                    }
                intent_stats[intent.intent_id]["count"] += 1
                intent_stats[intent.intent_id]["total_confidence"] += intent.confidence

        # 计算频率和平均置信度
        high_freq_intents = []
        for intent_id, stats in intent_stats.items():
            frequency = stats["count"] / total
            avg_confidence = stats["total_confidence"] / stats["count"]

            logger.debug(
                f"意图 {stats['intent_name_zh']} (ID={intent_id}): "
                f"频率={frequency:.1%}, 平均置信度={avg_confidence:.2f}"
            )

            if frequency >= self.HIGH_FREQUENCY_THRESHOLD:
                high_freq_intents.append({
                    "intent_id": intent_id,
                    "intent_name_zh": stats["intent_name_zh"],
                    "frequency": frequency,
                    "avg_confidence": avg_confidence,
                    "count": stats["count"],
                })

        # 按频率排序
        high_freq_intents.sort(key=lambda x: x["frequency"], reverse=True)
        return high_freq_intents

    def _generate_llm_recommendations(
        self,
        high_freq_intents: List[Dict[str, Any]],
        analysis_report: AnalysisReport
    ) -> List[str]:
        """调用 LLM 生成针对性建议

        Args:
            high_freq_intents: 高频意图列表
            analysis_report: 分析报告

        Returns:
            建议列表
        """
        # 构建输入提示
        intent_summary = []
        for intent in high_freq_intents:
            intent_summary.append({
                "intent_id": intent["intent_id"],
                "intent_name_zh": intent["intent_name_zh"],
                "frequency": f"{intent['frequency']:.1%}",
                "avg_confidence": f"{intent['avg_confidence']:.2f}",
                "case_count": intent["count"],
            })

        user_prompt = f"""请基于以下高频深层意图分析结果，生成针对性的改进建议。

## 高频深层意图统计

总投诉数：{analysis_report.analyzed_count} 条

{json.dumps(intent_summary, ensure_ascii=False, indent=2)}

## 要求

1. 针对每类高频意图，生成 1-2 条具体可操作的改进建议
2. 优先针对频率最高的问题
3. 每条建议要具体、可执行，不是空洞的口号
4. 按重要性（priority）和范围（scope）标注

请输出 JSON 格式的建议。"""

        try:
            logger.info("调用 LLM 生成针对性建议...")
            response = self.llm_client.analyze(user_prompt, RECOMMENDATION_SYSTEM_PROMPT)

            # 解析 JSON 响应
            result = json.loads(response)
            recommendations = []

            for item in result.get("recommendations", []):
                for suggestion in item.get("suggestions", []):
                    content = suggestion.get("content", "")
                    if content:
                        recommendations.append(content)

            # 如果 LLM 返回为空，fallback 到默认建议
            if not recommendations:
                logger.warning("LLM 返回的建议为空，使用默认建议")
                return self._generate_default_recommendations(high_freq_intents)

            return recommendations

        except json.JSONDecodeError as e:
            logger.error(f"LLM 响应 JSON 解析失败: {e}，使用默认建议")
            return self._generate_default_recommendations(high_freq_intents)
        except Exception as e:
            logger.error(f"LLM 建议生成失败: {e}，使用默认建议")
            return self._generate_default_recommendations(high_freq_intents)

    def _generate_default_recommendations(
        self, high_freq_intents: List[Dict[str, Any]]
    ) -> List[str]:
        """生成默认建议（不调用 LLM）

        Args:
            high_freq_intents: 高频意图列表

        Returns:
            建议列表
        """
        recommendations = []

        for intent in high_freq_intents:
            intent_id = intent["intent_id"]
            default_suggestions = self.DEFAULT_SUGGESTIONS.get(intent_id, [])

            for suggestion in default_suggestions:
                recommendations.append(suggestion["content"])

        return recommendations

    def _get_general_recommendations(self) -> List[str]:
        """返回通用建议（当无高频意图时）

        Returns:
            通用建议列表
        """
        return [
            "持续关注患者反馈，定期分析投诉数据，识别服务改进机会",
            "加强医护人员沟通技巧培训，提升患者就医体验",
            "优化就诊流程，减少患者等待时间",
            "建立完善的患者满意度调查机制，及时发现并解决问题",
        ]
