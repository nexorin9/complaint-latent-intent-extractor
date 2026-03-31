"""数据模型定义 - 使用 Pydantic 进行数据验证"""

from datetime import datetime
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field, field_validator


class ComplaintRecord(BaseModel):
    """投诉记录"""

    id: str = Field(..., description="投诉唯一标识")
    text: str = Field(..., description="投诉文本内容")
    timestamp: str = Field(..., description="投诉时间戳，格式：YYYY-MM-DD HH:MM:SS")
    department: str = Field(..., description="投诉涉及的科室")
    source: Optional[str] = Field(default="csv", description="数据来源")

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, v: str) -> str:
        """验证时间戳格式"""
        try:
            datetime.strptime(v, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            try:
                datetime.strptime(v, "%Y-%m-%d")
            except ValueError:
                raise ValueError(f"时间戳格式无效: {v}，期望格式：YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS")
        return v

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        """验证投诉文本不为空"""
        if not v or not v.strip():
            raise ValueError("投诉文本不能为空")
        return v.strip()


class DeepIntentResult(BaseModel):
    """深层意图分析结果"""

    intent_id: int = Field(..., ge=0, le=5, description="意图分类 ID (0-5)")
    intent_name_zh: str = Field(..., description="意图中文名称")
    confidence: float = Field(..., ge=0.0, le=1.0, description="置信度 (0-1)")
    evidence: str = Field(..., description="支持该分类的文本证据")
    latent_unsaid_text: str = Field(..., description="患者未明确表达但隐含的深层心理诉求")

    @field_validator("confidence")
    @classmethod
    def validate_confidence(cls, v: float) -> float:
        """确保置信度在有效范围内"""
        if v < 0.0 or v > 1.0:
            raise ValueError(f"置信度必须在 0-1 之间，当前值: {v}")
        return round(v, 3)


class ComplaintAnalysis(BaseModel):
    """单条投诉的分析结果"""

    complaint_id: str = Field(..., description="投诉唯一标识")
    original_text: str = Field(..., description="原始投诉文本")
    intents: List[DeepIntentResult] = Field(default_factory=list, description="识别出的深层意图列表")
    summary: str = Field(default="", description="投诉概要描述")

    @field_validator("intents")
    @classmethod
    def validate_intents(cls, v: List[DeepIntentResult]) -> List[DeepIntentResult]:
        """验证意图列表不为空"""
        if not v:
            raise ValueError("每条投诉至少需要识别出一个深层意图")
        return v

    def get_top_intent(self) -> DeepIntentResult:
        """获取置信度最高的意图"""
        return max(self.intents, key=lambda x: x.confidence)


class HighRiskComplaint(BaseModel):
    """高风险投诉"""

    complaint_id: str = Field(..., description="投诉唯一标识")
    original_text: str = Field(..., description="原始投诉文本")
    department: str = Field(..., description="投诉科室")
    top_intent: str = Field(..., description="最主要深层意图")
    top_confidence: float = Field(..., description="最高置信度")
    all_intents: List[DeepIntentResult] = Field(..., description="所有识别出的意图")
    risk_score: float = Field(..., description="风险评分 (0-1)")


class AnalysisReport(BaseModel):
    """完整分析报告"""

    total_complaints: int = Field(..., ge=0, description="投诉总数")
    analyzed_count: int = Field(..., ge=0, description="成功分析数量")
    intent_distribution: Dict[str, int] = Field(
        default_factory=dict, description="各深层意图分布统计"
    )
    intent_distribution_detail: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="各深层意图的详细分布（包含置信度和数量）",
    )
    high_risk_complaints: List[HighRiskComplaint] = Field(
        default_factory=list, description="高风险投诉列表"
    )
    department_stats: Dict[str, int] = Field(
        default_factory=dict, description="各科室投诉数量统计"
    )
    recommendations: List[str] = Field(default_factory=list, description="改进建议列表")
    generated_at: str = Field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        description="报告生成时间",
    )
    model_used: Optional[str] = Field(default=None, description="使用的模型名称")

    @field_validator("total_complaints", "analyzed_count")
    @classmethod
    def validate_counts(cls, v: int) -> int:
        """验证计数为非负数"""
        if v < 0:
            raise ValueError("数量不能为负数")
        return v
