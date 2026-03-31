"""测试建议生成器"""

import json
import pytest
from unittest.mock import Mock, patch

from src.models import (
    DeepIntentResult,
    HighRiskComplaint,
    AnalysisReport,
)
from src.recommender import RecommendationEngine


class MockLLMClient:
    """Mock LLM 客户端"""

    def __init__(self, response_text: str):
        self.response_text = response_text

    def analyze(self, text: str, system_prompt: str) -> str:
        return self.response_text


class TestRecommendationEngine:
    """测试 RecommendationEngine"""

    def test_generate_recommendations_no_high_frequency(self):
        """测试无高频意图时返回通用建议"""
        engine = RecommendationEngine(llm_client=None)

        # 创建无高频意图的报告
        report = AnalysisReport(
            total_complaints=10,
            analyzed_count=10,
            intent_distribution={"过度医疗感": 1},  # 只有10%频率
            high_risk_complaints=[],
            department_stats={"内科": 10},
        )

        recommendations = engine.generate_recommendations(report)

        # 应该返回通用建议
        assert len(recommendations) > 0
        assert "持续关注患者反馈" in recommendations[0] or any(
            "沟通技巧" in r or "就诊流程" in r for r in recommendations
        )

    def test_generate_recommendations_with_high_frequency(self, sample_analysis_report):
        """测试有高频意图时返回针对性建议"""
        engine = RecommendationEngine(llm_client=None)

        recommendations = engine.generate_recommendations(sample_analysis_report)

        # 等待焦虑和尊严感缺失各占50%，都超过20%阈值
        assert len(recommendations) > 0
        # 建议应该包含针对等待焦虑和尊严感缺失的内容
        all_text = " ".join(recommendations)
        # 默认建议会包含这些关键词
        assert "等待" in all_text or "焦虑" in all_text or "服务" in all_text

    def test_generate_recommendations_filters_low_confidence(self):
        """测试过滤低置信度意图"""
        engine = RecommendationEngine(llm_client=None)

        # 创建一个高风险投诉但置信度低于阈值
        low_conf_intent = DeepIntentResult(
            intent_id=3,
            intent_name_zh="等待焦虑",
            confidence=0.3,  # 低于 0.5 阈值
            evidence="等了",
            latent_unsaid_text="希望减少等待"
        )

        high_risk = HighRiskComplaint(
            complaint_id="test_001",
            original_text="等了一会儿",
            department="内科",
            top_intent="等待焦虑",
            top_confidence=0.3,
            all_intents=[low_conf_intent],
            risk_score=0.3
        )

        report = AnalysisReport(
            total_complaints=5,
            analyzed_count=5,
            intent_distribution={"等待焦虑": 1},
            high_risk_complaints=[high_risk],
            department_stats={"内科": 5},
        )

        recommendations = engine.generate_recommendations(report)

        # 低置信度意图被过滤，返回通用建议
        assert len(recommendations) > 0

    def test_extract_high_frequency_intents(self, sample_analysis_report):
        """测试提取高频意图"""
        engine = RecommendationEngine(llm_client=None)

        high_freq = engine._extract_high_frequency_intents(sample_analysis_report)

        assert len(high_freq) == 2  # 等待焦虑和尊严感缺失
        # 按频率排序
        assert high_freq[0]["frequency"] >= high_freq[1]["frequency"]

    def test_generate_default_recommendations(self):
        """测试生成默认建议"""
        engine = RecommendationEngine(llm_client=None)

        high_freq_intents = [
            {
                "intent_id": 3,
                "intent_name_zh": "等待焦虑",
                "frequency": 0.5,
                "avg_confidence": 0.85,
                "count": 5
            },
            {
                "intent_id": 1,
                "intent_name_zh": "尊严感缺失",
                "frequency": 0.3,
                "avg_confidence": 0.75,
                "count": 3
            }
        ]

        recommendations = engine._generate_default_recommendations(high_freq_intents)

        assert len(recommendations) > 0
        # 等待焦虑应该有2条默认建议，尊严感缺失也应有2条
        assert len(recommendations) >= 4

    def test_generate_llm_recommendations_success(self, sample_analysis_report):
        """测试 LLM 生成建议成功"""
        llm_response = {
            "recommendations": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "suggestions": [
                        {
                            "content": "推行分时段预约就诊",
                            "priority": "high",
                            "scope": "院级"
                        }
                    ]
                }
            ]
        }
        mock_client = MockLLMClient(json.dumps(llm_response))

        engine = RecommendationEngine(llm_client=mock_client)

        recommendations = engine.generate_recommendations(sample_analysis_report)

        assert len(recommendations) > 0
        assert "分时段预约" in recommendations[0]

    def test_generate_llm_recommendations_invalid_json(self, sample_analysis_report):
        """测试 LLM 返回无效 JSON 时 fallback"""
        mock_client = MockLLMClient("这不是有效的 JSON {{{")

        engine = RecommendationEngine(llm_client=mock_client)

        recommendations = engine.generate_recommendations(sample_analysis_report)

        # 应该 fallback 到默认建议
        assert len(recommendations) > 0

    def test_generate_llm_recommendations_empty_response(self, sample_analysis_report):
        """测试 LLM 返回空建议时 fallback"""
        llm_response = {"recommendations": []}
        mock_client = MockLLMClient(json.dumps(llm_response))

        engine = RecommendationEngine(llm_client=mock_client)

        recommendations = engine.generate_recommendations(sample_analysis_report)

        # 应该 fallback 到默认建议
        assert len(recommendations) > 0

    def test_get_general_recommendations(self):
        """测试获取通用建议"""
        engine = RecommendationEngine(llm_client=None)

        recommendations = engine._get_general_recommendations()

        assert len(recommendations) == 4
        assert any("患者反馈" in r for r in recommendations)
        assert any("沟通技巧" in r for r in recommendations)
        assert any("就诊流程" in r for r in recommendations)
        assert any("满意度" in r for r in recommendations)

    def test_all_intent_types_have_default_suggestions(self):
        """测试所有意图类型都有默认建议"""
        engine = RecommendationEngine(llm_client=None)

        # 6种意图类型
        intent_ids = [0, 1, 2, 3, 4, 5]
        intent_names = ["过度医疗感", "尊严感缺失", "信息不对称", "等待焦虑", "流程缺陷", "期望落差"]

        for intent_id, intent_name in zip(intent_ids, intent_names):
            assert intent_id in engine.DEFAULT_SUGGESTIONS
            suggestions = engine.DEFAULT_SUGGESTIONS[intent_id]
            assert len(suggestions) == 2  # 每种意图2条建议
            for suggestion in suggestions:
                assert "content" in suggestion
                assert "priority" in suggestion
                assert "scope" in suggestion

    def test_high_frequency_threshold(self):
        """测试高频阈值配置"""
        assert RecommendationEngine.HIGH_FREQUENCY_THRESHOLD == 0.20
        assert RecommendationEngine.CONFIDENCE_THRESHOLD == 0.5
