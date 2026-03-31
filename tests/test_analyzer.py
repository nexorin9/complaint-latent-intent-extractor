"""测试分析引擎"""

import json
import pytest
from unittest.mock import Mock, patch, MagicMock

from src.models import ComplaintRecord, DeepIntentResult, ComplaintAnalysis
from src.analyzer import ComplaintAnalyzer, AnalyzerError, JSONParseError


class MockLLMClient:
    """Mock LLM 客户端，返回预设的 JSON 字符串"""

    def __init__(self, response_text: str = None):
        self.response_text = response_text or json.dumps({
            "intents": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.90,
                    "evidence": "等了2个小时才看到病",
                    "latent_unsaid_text": "患者希望就医流程更高效"
                }
            ]
        })

    def analyze(self, text: str, system_prompt: str) -> str:
        return self.response_text


class TestComplaintAnalyzer:
    """测试 ComplaintAnalyzer"""

    def test_load_taxonomy(self, sample_taxonomy, tmp_path):
        """测试加载分类体系"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        analyzer = ComplaintAnalyzer(taxonomy_path=str(taxonomy_path))
        assert analyzer.taxonomy is not None
        assert "intents" in analyzer.taxonomy

    def test_load_taxonomy_not_found(self):
        """测试分类体系文件不存在"""
        with pytest.raises(AnalyzerError, match="不存在"):
            ComplaintAnalyzer(taxonomy_path="nonexistent.json")

    def test_load_taxonomy_invalid_json(self, tmp_path):
        """测试无效 JSON 格式"""
        taxonomy_path = tmp_path / "bad_taxonomy.json"
        taxonomy_path.write_text("not valid json{{{", encoding="utf-8")

        with pytest.raises(AnalyzerError, match="格式错误"):
            ComplaintAnalyzer(taxonomy_path=str(taxonomy_path))

    def test_analyze_single_success(self, sample_taxonomy, tmp_path):
        """测试单条投诉分析成功"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_response = {
            "intents": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.90,
                    "evidence": "等了2个小时才看到病",
                    "latent_unsaid_text": "患者希望就医流程更高效"
                }
            ]
        }
        mock_client = MockLLMClient(json.dumps(mock_response))

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaint = ComplaintRecord(
            id="test_001",
            text="等了2个小时才看到病",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        )

        intents = analyzer.analyze_single(complaint)

        assert len(intents) == 1
        assert intents[0].intent_id == 3
        assert intents[0].intent_name_zh == "等待焦虑"
        assert intents[0].confidence == 0.90

    def test_analyze_single_multiple_intents(self, sample_taxonomy, tmp_path):
        """测试返回多个意图"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_response = {
            "intents": [
                {
                    "intent_id": 1,
                    "intent_name_zh": "尊严感缺失",
                    "confidence": 0.85,
                    "evidence": "护士态度很差",
                    "latent_unsaid_text": "希望被尊重"
                },
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.72,
                    "evidence": "等了2个小时",
                    "latent_unsaid_text": "希望减少等待"
                }
            ]
        }
        mock_client = MockLLMClient(json.dumps(mock_response))

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaint = ComplaintRecord(
            id="test_002",
            text="等了2个小时，护士态度也很差",
            timestamp="2024-01-15 10:30:00",
            department="外科"
        )

        intents = analyzer.analyze_single(complaint)

        assert len(intents) == 2
        assert intents[0].intent_id == 1
        assert intents[1].intent_id == 3

    def test_analyze_single_json_parse_error_after_retries(self, sample_taxonomy, tmp_path):
        """测试重试次数用尽后抛出异常"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_client = MockLLMClient("invalid json {{{")

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaint = ComplaintRecord(
            id="test_004",
            text="等了2个小时才看到病",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        )

        with pytest.raises(JSONParseError):
            analyzer.analyze_single(complaint, max_retries=0)

    def test_extract_json_from_markdown(self, sample_taxonomy, tmp_path):
        """测试从 Markdown 代码块中提取 JSON"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        markdown_response = '''```json
{
  "intents": [
    {
      "intent_id": 3,
      "intent_name_zh": "等待焦虑",
      "confidence": 0.90,
      "evidence": "等了2个小时",
      "latent_unsaid_text": "希望减少等待"
    }
  ]
}
```'''
        mock_client = MockLLMClient(markdown_response)

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaint = ComplaintRecord(
            id="test_005",
            text="等了2个小时才看到病",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        )

        intents = analyzer.analyze_single(complaint)
        assert len(intents) == 1
        assert intents[0].intent_id == 3

    def test_fix_common_json_issues(self, sample_taxonomy, tmp_path):
        """测试修复常见 JSON 问题 - 尾部逗号"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        # JSON with trailing comma before closing brace (fixable by replace)
        json_with_trailing_comma = '{"intents":[{"intent_id":3,"intent_name_zh":"等待焦虑","confidence":0.90,"evidence":"等了2个小时","latent_unsaid_text":"希望减少等待"},]}'
        mock_client = MockLLMClient(json_with_trailing_comma)

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaint = ComplaintRecord(
            id="test_006",
            text="等了2个小时才看到病",
            timestamp="2024-01-15 10:30:00",
            department="内科"
        )

        # Should not raise - the trailing comma before } should be fixed
        intents = analyzer.analyze_single(complaint)
        assert len(intents) == 1


class TestAnalyzerBatch:
    """测试批量分析功能"""

    def test_analyze_batch_success(self, sample_taxonomy, tmp_path):
        """测试批量分析成功"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_response = {
            "intents": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.90,
                    "evidence": "等了2个小时",
                    "latent_unsaid_text": "希望减少等待"
                }
            ]
        }
        mock_client = MockLLMClient(json.dumps(mock_response))

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaints = [
            ComplaintRecord(
                id="batch_001",
                text="等了2个小时才看到病",
                timestamp="2024-01-15 10:30:00",
                department="内科"
            ),
            ComplaintRecord(
                id="batch_002",
                text="等了3个小时",
                timestamp="2024-01-15 11:00:00",
                department="外科"
            ),
        ]

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        results = analyzer.analyze_batch(complaints, output_dir=str(output_dir))

        assert len(results) == 2
        assert results[0].complaint_id == "batch_001"
        assert results[1].complaint_id == "batch_002"

    def test_analyze_batch_with_checkpoint(self, sample_taxonomy, tmp_path):
        """测试带断点续传的批量分析"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_response = {
            "intents": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.90,
                    "evidence": "等了2个小时",
                    "latent_unsaid_text": "希望减少等待"
                }
            ]
        }

        call_count = [0]

        def mock_analyze(text, system_prompt):
            call_count[0] += 1
            return json.dumps(mock_response)

        mock_client = Mock()
        mock_client.analyze = mock_analyze

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        # 创建已有断点文件
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        checkpoint_path = output_dir / ".checkpoint.json"
        checkpoint_data = {
            "completed_ids": ["batch_001"],
            "results": [
                {
                    "complaint_id": "batch_001",
                    "original_text": "等了2个小时才看到病",
                    "intents": [mock_response["intents"][0]],
                    "summary": "主要反映等待焦虑"
                }
            ]
        }
        with open(checkpoint_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, ensure_ascii=False)

        complaints = [
            ComplaintRecord(
                id="batch_001",
                text="等了2个小时才看到病",
                timestamp="2024-01-15 10:30:00",
                department="内科"
            ),
            ComplaintRecord(
                id="batch_002",
                text="等了3个小时",
                timestamp="2024-01-15 11:00:00",
                department="外科"
            ),
        ]

        results = analyzer.analyze_batch(complaints, output_dir=str(output_dir), resume=True)

        # batch_001 被跳过，只处理 batch_002
        assert len(results) == 1
        assert results[0].complaint_id == "batch_002"
        assert call_count[0] == 1  # 只调用一次

    def test_analyze_batch_progress_callback(self, sample_taxonomy, tmp_path):
        """测试批量分析进度回调"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_response = {
            "intents": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.90,
                    "evidence": "等了2个小时",
                    "latent_unsaid_text": "希望减少等待"
                }
            ]
        }
        mock_client = MockLLMClient(json.dumps(mock_response))

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaints = [
            ComplaintRecord(
                id="callback_001",
                text="等了2个小时才看到病",
                timestamp="2024-01-15 10:30:00",
                department="内科"
            ),
            ComplaintRecord(
                id="callback_002",
                text="等了3个小时",
                timestamp="2024-01-15 11:00:00",
                department="外科"
            ),
        ]

        progress_calls = []

        def progress_callback(current, total, analysis):
            progress_calls.append((current, total, analysis.complaint_id))

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        analyzer.analyze_batch(
            complaints,
            progress_callback=progress_callback,
            output_dir=str(output_dir)
        )

        assert len(progress_calls) == 2
        assert progress_calls[0] == (1, 2, "callback_001")
        assert progress_calls[1] == (2, 2, "callback_002")

    def test_analyze_batch_success_no_output_dir(self, sample_taxonomy, tmp_path):
        """测试批量分析成功（不指定输出目录，无断点续传）"""
        taxonomy_path = tmp_path / "taxonomy.json"
        with open(taxonomy_path, "w", encoding="utf-8") as f:
            json.dump(sample_taxonomy, f, ensure_ascii=False)

        mock_response = {
            "intents": [
                {
                    "intent_id": 3,
                    "intent_name_zh": "等待焦虑",
                    "confidence": 0.90,
                    "evidence": "等了2个小时",
                    "latent_unsaid_text": "希望减少等待"
                }
            ]
        }
        mock_client = MockLLMClient(json.dumps(mock_response))

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=mock_client
        )

        complaints = [
            ComplaintRecord(
                id="batch_001",
                text="等了2个小时才看到病",
                timestamp="2024-01-15 10:30:00",
                department="内科"
            ),
            ComplaintRecord(
                id="batch_002",
                text="等了3个小时",
                timestamp="2024-01-15 11:00:00",
                department="外科"
            ),
        ]

        # 不指定 output_dir
        results = analyzer.analyze_batch(complaints, output_dir=None)

        assert len(results) == 2
        assert results[0].complaint_id == "batch_001"
        assert results[1].complaint_id == "batch_002"
