"""测试数据模型"""

import pytest
from datetime import datetime

from src.models import (
    ComplaintRecord,
    DeepIntentResult,
    ComplaintAnalysis,
    HighRiskComplaint,
    AnalysisReport,
)


class TestComplaintRecord:
    """测试 ComplaintRecord 模型"""

    def test_valid_complaint_record(self):
        """测试有效投诉记录"""
        record = ComplaintRecord(
            id="test_001",
            text="等了2个小时才看到病",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        )
        assert record.id == "test_001"
        assert record.text == "等了2个小时才看到病"
        assert record.timestamp == "2024-01-15 10:30:00"
        assert record.department == "内科"
        assert record.source == "csv"  # 默认值

    def test_valid_complaint_record_simple_date(self):
        """测试简单日期格式"""
        record = ComplaintRecord(
            id="test_002",
            text="护士态度很差",
            timestamp="2024-01-15",
            department="外科"
        )
        assert record.timestamp == "2024-01-15"

    def test_invalid_timestamp_format(self):
        """测试无效时间戳格式"""
        with pytest.raises(ValueError, match="时间戳格式无效"):
            ComplaintRecord(
                id="test_003",
                text="测试投诉",
                timestamp="2024/01/15",  # 错误格式
                department="内科"
            )

    def test_empty_text_rejected(self):
        """测试空文本被拒绝"""
        with pytest.raises(ValueError, match="投诉文本不能为空"):
            ComplaintRecord(
                id="test_004",
                text="   ",  # 空白文本
                timestamp="2024-01-15 10:30:00",
                department="内科"
            )

    def test_text_is_stripped(self):
        """测试文本被去除首尾空格"""
        record = ComplaintRecord(
            id="test_005",
            text="  测试投诉文本  ",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        )
        assert record.text == "测试投诉文本"


class TestDeepIntentResult:
    """测试 DeepIntentResult 模型"""

    def test_valid_deep_intent(self):
        """测试有效深层意图"""
        intent = DeepIntentResult(
            intent_id=3,
            intent_name_zh="等待焦虑",
            confidence=0.85,
            evidence="等了2个小时",
            latent_unsaid_text="希望减少等待"
        )
        assert intent.intent_id == 3
        assert intent.intent_name_zh == "等待焦虑"
        assert intent.confidence == 0.85
        assert intent.evidence == "等了2个小时"
        assert intent.latent_unsaid_text == "希望减少等待"

    def test_confidence_rounded_to_three_decimals(self):
        """测试置信度被四舍五入到3位小数"""
        intent = DeepIntentResult(
            intent_id=0,
            intent_name_zh="过度医疗感",
            confidence=0.85555,
            evidence="做了很多检查",
            latent_unsaid_text="希望透明"
        )
        assert intent.confidence == 0.856

    def test_confidence_boundary_values(self):
        """测试置信度边界值"""
        # 最小值 0
        intent_min = DeepIntentResult(
            intent_id=0,
            intent_name_zh="过度医疗感",
            confidence=0.0,
            evidence="无",
            latent_unsaid_text="无"
        )
        assert intent_min.confidence == 0.0

        # 最大值 1
        intent_max = DeepIntentResult(
            intent_id=0,
            intent_name_zh="过度医疗感",
            confidence=1.0,
            evidence="满",
            latent_unsaid_text="满"
        )
        assert intent_max.confidence == 1.0

    def test_invalid_confidence_negative(self):
        """测试负数置信度被拒绝"""
        with pytest.raises(ValueError):
            DeepIntentResult(
                intent_id=0,
                intent_name_zh="过度医疗感",
                confidence=-0.1,
                evidence="测试",
                latent_unsaid_text="测试"
            )

    def test_invalid_confidence_too_high(self):
        """测试超过1的置信度被拒绝"""
        with pytest.raises(ValueError):
            DeepIntentResult(
                intent_id=0,
                intent_name_zh="过度医疗感",
                confidence=1.5,
                evidence="测试",
                latent_unsaid_text="测试"
            )

    def test_invalid_intent_id_negative(self):
        """测试负数意图ID被拒绝"""
        with pytest.raises(ValueError):
            DeepIntentResult(
                intent_id=-1,
                intent_name_zh="过度医疗感",
                confidence=0.8,
                evidence="测试",
                latent_unsaid_text="测试"
            )

    def test_invalid_intent_id_too_high(self):
        """测试超过5的意图ID被拒绝"""
        with pytest.raises(ValueError):
            DeepIntentResult(
                intent_id=6,
                intent_name_zh="无效意图",
                confidence=0.8,
                evidence="测试",
                latent_unsaid_text="测试"
            )

    def test_intent_id_boundary_values(self):
        """测试意图ID边界值"""
        # 最小值 0
        intent_min = DeepIntentResult(
            intent_id=0,
            intent_name_zh="过度医疗感",
            confidence=0.8,
            evidence="测试",
            latent_unsaid_text="测试"
        )
        assert intent_min.intent_id == 0

        # 最大值 5
        intent_max = DeepIntentResult(
            intent_id=5,
            intent_name_zh="期望落差",
            confidence=0.8,
            evidence="测试",
            latent_unsaid_text="测试"
        )
        assert intent_max.intent_id == 5


class TestComplaintAnalysis:
    """测试 ComplaintAnalysis 模型"""

    def test_valid_complaint_analysis(self, sample_deep_intent_result):
        """测试有效投诉分析"""
        analysis = ComplaintAnalysis(
            complaint_id="test_001",
            original_text="等了2个小时才看到病",
            intents=[sample_deep_intent_result],
            summary="主要反映等待焦虑"
        )
        assert analysis.complaint_id == "test_001"
        assert len(analysis.intents) == 1
        assert analysis.summary == "主要反映等待焦虑"

    def test_empty_intents_rejected(self):
        """测试空意图列表被拒绝"""
        with pytest.raises(ValueError, match="至少需要识别出一个深层意图"):
            ComplaintAnalysis(
                complaint_id="test_002",
                original_text="测试",
                intents=[],  # 空列表
                summary="无"
            )

    def test_get_top_intent(self):
        """测试获取最高置信度意图"""
        lower_confidence_intent = DeepIntentResult(
            intent_id=1,
            intent_name_zh="尊严感缺失",
            confidence=0.5,
            evidence="护士态度差",
            latent_unsaid_text="希望被尊重"
        )
        higher_confidence_intent = DeepIntentResult(
            intent_id=3,
            intent_name_zh="等待焦虑",
            confidence=0.85,
            evidence="等了2个小时",
            latent_unsaid_text="希望减少等待"
        )

        analysis = ComplaintAnalysis(
            complaint_id="test_003",
            original_text="等了2个小时才看到病",
            intents=[lower_confidence_intent, higher_confidence_intent],
            summary="等待焦虑"
        )

        top = analysis.get_top_intent()
        assert top.intent_id == 3  # 置信度0.85 > 0.5


class TestHighRiskComplaint:
    """测试 HighRiskComplaint 模型"""

    def test_valid_high_risk_complaint(self, sample_deep_intent_result):
        """测试有效高风险投诉"""
        complaint = HighRiskComplaint(
            complaint_id="test_001",
            original_text="等了2个小时才看到病",
            department="内科",
            top_intent="等待焦虑",
            top_confidence=0.90,
            all_intents=[sample_deep_intent_result],
            risk_score=0.90
        )
        assert complaint.complaint_id == "test_001"
        assert complaint.top_intent == "等待焦虑"
        assert complaint.risk_score == 0.90


class TestAnalysisReport:
    """测试 AnalysisReport 模型"""

    def test_valid_analysis_report(self, sample_analysis_report):
        """测试有效分析报告"""
        assert sample_analysis_report.total_complaints == 2
        assert sample_analysis_report.analyzed_count == 2
        assert len(sample_analysis_report.intent_distribution) == 2
        assert len(sample_analysis_report.high_risk_complaints) == 2

    def test_negative_total_rejected(self):
        """测试负数总数被拒绝"""
        with pytest.raises(ValueError):
            AnalysisReport(
                total_complaints=-1,
                analyzed_count=0
            )

    def test_generated_at_default(self):
        """测试生成时间默认值"""
        report = AnalysisReport(
            total_complaints=0,
            analyzed_count=0
        )
        # 验证是有效的日期时间格式
        datetime.strptime(report.generated_at, "%Y-%m-%d %H:%M:%S")

    def test_model_used_optional(self):
        """测试模型名称为可选"""
        report = AnalysisReport(
            total_complaints=5,
            analyzed_count=3
        )
        assert report.model_used is None

    def test_recommendations_default_empty(self):
        """测试建议列表默认为空"""
        report = AnalysisReport(
            total_complaints=0,
            analyzed_count=0
        )
        assert report.recommendations == []
