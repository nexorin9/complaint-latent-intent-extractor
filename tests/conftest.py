"""共享的 pytest fixtures"""

import sys
import os
import json
import tempfile
from pathlib import Path

import pytest

# 确保 src 目录在 Python 路径中
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def sample_complaint_record():
    """提供示例投诉记录数据"""
    from src.models import ComplaintRecord
    return ComplaintRecord(
        id="test_001",
        text="医生让我做了很多检查，感觉是在浪费钱",
        timestamp="2024-01-15 10:30:00",
        department="内科"
    )


@pytest.fixture
def sample_deep_intent_result():
    """提供示例深层意图结果"""
    from src.models import DeepIntentResult
    return DeepIntentResult(
        intent_id=0,
        intent_name_zh="过度医疗感",
        confidence=0.85,
        evidence="医生让我做了很多检查",
        latent_unsaid_text="患者希望医生的诊疗决策能更透明"
    )


@pytest.fixture
def sample_taxonomy():
    """提供示例分类体系数据"""
    return {
        "version": "1.0",
        "description": "患者投诉深层意图分类体系",
        "intents": [
            {
                "id": 0,
                "name_zh": "过度医疗感",
                "name_en": "Perceived Over-treatment",
                "definition": "患者感觉被过度检查、过度治疗",
                "keywords": ["过度检查", "过度治疗"],
                "llm_prompt_hint": "患者是否感觉被要求做了不必要的检查或治疗？"
            },
            {
                "id": 1,
                "name_zh": "尊严感缺失",
                "name_en": "Dignity Violation",
                "definition": "患者感觉在就医过程中人格尊严被侵犯",
                "keywords": ["被吼", "不尊重"],
                "llm_prompt_hint": "患者是否感到人格尊严受到侵犯？"
            },
            {
                "id": 2,
                "name_zh": "信息不对称",
                "name_en": "Information Asymmetry",
                "definition": "患者感觉知情权被侵犯",
                "keywords": ["不知道", "没说清楚"],
                "llm_prompt_hint": "患者是否感觉对自己的病情缺乏了解？"
            },
            {
                "id": 3,
                "name_zh": "等待焦虑",
                "name_en": "Waiting Anxiety",
                "definition": "患者对等待时间过长表示不满",
                "keywords": ["等太久", "排队"],
                "llm_prompt_hint": "患者是否对等待环节表达了强烈不满？"
            },
            {
                "id": 4,
                "name_zh": "流程缺陷",
                "name_en": "Process Deficiency",
                "definition": "患者认为医院流程设计不合理",
                "keywords": ["流程乱", "跑断腿"],
                "llm_prompt_hint": "患者是否因为医院流程设计问题而遭遇困难？"
            },
            {
                "id": 5,
                "name_zh": "期望落差",
                "name_en": "Expectation Gap",
                "definition": "患者实际就医体验与心理预期有较大差距",
                "keywords": ["失望", "不符预期"],
                "llm_prompt_hint": "患者是否表达了实际体验与预期之间的差距？"
            }
        ]
    }


@pytest.fixture
def temp_csv_file(sample_complaints_csv_content):
    """创建临时 CSV 文件"""
    with tempfile.NamedTemporaryFile(
        mode='w',
        suffix='.csv',
        encoding='utf-8',
        delete=False
    ) as f:
        f.write(sample_complaints_csv_content)
        temp_path = f.name

    yield temp_path

    # 清理
    if os.path.exists(temp_path):
        os.unlink(temp_path)


@pytest.fixture
def temp_csv_file_gbk():
    """创建 GBK 编码的临时 CSV 文件"""
    content = """id,text,timestamp,department
gbk_001,等了2个小时才看到病,2024-01-15 10:30:00,内科
gbk_002,护士态度很差，吼我,2024-01-15 11:00:00,外科
"""
    with tempfile.NamedTemporaryFile(
        mode='w',
        suffix='.csv',
        encoding='gbk',
        delete=False
    ) as f:
        f.write(content)
        temp_path = f.name

    yield temp_path

    # 清理
    if os.path.exists(temp_path):
        os.unlink(temp_path)


@pytest.fixture
def temp_txt_file():
    """创建临时 TXT 文件"""
    content = """等了2个小时才看到病
护士态度很差，吼我
医生没说清楚这个药有什么副作用
"""
    with tempfile.NamedTemporaryFile(
        mode='w',
        suffix='.txt',
        encoding='utf-8',
        delete=False
    ) as f:
        f.write(content)
        temp_path = f.name

    yield temp_path

    # 清理
    if os.path.exists(temp_path):
        os.unlink(temp_path)


@pytest.fixture
def sample_complaints_csv_content():
    """示例 CSV 文件内容"""
    return """id,text,timestamp,department
test_001,等了2个小时才看到病,2024-01-15 10:30:00,内科
test_002,护士态度很差，吼我,2024-01-15 11:00:00,外科
test_003,医生没说清楚这个药有什么副作用,2024-01-15 14:00:00,内科
"""


@pytest.fixture
def mock_llm_response():
    """Mock LLM 响应 JSON"""
    return {
        "intents": [
            {
                "intent_id": 3,
                "intent_name_zh": "等待焦虑",
                "confidence": 0.90,
                "evidence": "等了2个小时才看到病",
                "latent_unsaid_text": "患者希望就医流程更高效，减少无谓等待"
            }
        ]
    }


@pytest.fixture
def mock_llm_response_multiple():
    """Mock LLM 响应（多个意图）"""
    return {
        "intents": [
            {
                "intent_id": 1,
                "intent_name_zh": "尊严感缺失",
                "confidence": 0.85,
                "evidence": "护士态度很差，吼我",
                "latent_unsaid_text": "患者希望得到基本的人格尊重和耐心沟通"
            },
            {
                "intent_id": 3,
                "intent_name_zh": "等待焦虑",
                "confidence": 0.72,
                "evidence": "等了2个小时才看到病",
                "latent_unsaid_text": "患者希望就医流程更高效"
            }
        ]
    }


@pytest.fixture
def sample_analysis_report(sample_taxonomy):
    """提供完整分析报告样例"""
    from src.models import (
        ComplaintRecord,
        DeepIntentResult,
        ComplaintAnalysis,
        HighRiskComplaint,
        AnalysisReport,
    )

    complaints = [
        ComplaintRecord(
            id="test_001",
            text="等了2个小时才看到病",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        ),
        ComplaintRecord(
            id="test_002",
            text="护士态度很差，吼我",
            timestamp="2024-01-15 11:00:00",
            department="外科"
        ),
    ]

    analyses = [
        ComplaintAnalysis(
            complaint_id="test_001",
            original_text="等了2个小时才看到病",
            intents=[
                DeepIntentResult(
                    intent_id=3,
                    intent_name_zh="等待焦虑",
                    confidence=0.90,
                    evidence="等了2个小时",
                    latent_unsaid_text="希望减少等待"
                )
            ],
            summary="该投诉主要反映【等待焦虑】"
        ),
        ComplaintAnalysis(
            complaint_id="test_002",
            original_text="护士态度很差，吼我",
            intents=[
                DeepIntentResult(
                    intent_id=1,
                    intent_name_zh="尊严感缺失",
                    confidence=0.85,
                    evidence="护士态度差，吼我",
                    latent_unsaid_text="希望被尊重"
                )
            ],
            summary="该投诉主要反映【尊严感缺失】"
        ),
    ]

    high_risk = [
        HighRiskComplaint(
            complaint_id="test_001",
            original_text="等了2个小时才看到病",
            department="内科",
            top_intent="等待焦虑",
            top_confidence=0.90,
            all_intents=[
                DeepIntentResult(
                    intent_id=3,
                    intent_name_zh="等待焦虑",
                    confidence=0.90,
                    evidence="等了2个小时",
                    latent_unsaid_text="希望减少等待"
                )
            ],
            risk_score=0.90
        ),
        HighRiskComplaint(
            complaint_id="test_002",
            original_text="护士态度很差，吼我",
            department="外科",
            top_intent="尊严感缺失",
            top_confidence=0.85,
            all_intents=[
                DeepIntentResult(
                    intent_id=1,
                    intent_name_zh="尊严感缺失",
                    confidence=0.85,
                    evidence="护士态度差，吼我",
                    latent_unsaid_text="希望被尊重"
                )
            ],
            risk_score=0.85
        ),
    ]

    return AnalysisReport(
        total_complaints=2,
        analyzed_count=2,
        intent_distribution={"等待焦虑": 1, "尊严感缺失": 1},
        intent_distribution_detail={
            "等待焦虑": {"count": 1, "avg_confidence": 0.90},
            "尊严感缺失": {"count": 1, "avg_confidence": 0.85}
        },
        high_risk_complaints=high_risk,
        department_stats={"内科": 1, "外科": 1},
        recommendations=["建议1", "建议2"],
        model_used="gpt-4o-mini"
    )
