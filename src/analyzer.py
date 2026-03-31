"""深层意图分析引擎 - 核心分析逻辑"""

import json
import logging
from pathlib import Path
from typing import List, Callable, Optional, Dict, Any

from .models import (
    ComplaintRecord,
    DeepIntentResult,
    ComplaintAnalysis,
)
from .llm_client import ChatGPTClient
from .prompts import SYSTEM_PROMPT, build_user_prompt

logger = logging.getLogger(__name__)


class AnalyzerError(Exception):
    """分析器异常"""
    pass


class JSONParseError(AnalyzerError):
    """JSON 解析错误"""
    pass


class ComplaintAnalyzer:
    """患者投诉深层意图分析器"""

    def __init__(
        self,
        taxonomy_path: str = "config/deep_intent_taxonomy.json",
        llm_client: Optional[ChatGPTClient] = None,
    ):
        """
        初始化分析器

        Args:
            taxonomy_path: 深层意图分类体系文件路径
            llm_client: LLM 客户端实例，若为 None 则创建新实例
        """
        self.taxonomy = self._load_taxonomy(taxonomy_path)
        self.llm_client = llm_client or ChatGPTClient()

    def _load_taxonomy(self, path: str) -> Dict[str, Any]:
        """加载深层意图分类体系"""
        try:
            with open(path, "r", encoding="utf-8") as f:
                taxonomy = json.load(f)
            logger.info(f"成功加载分类体系: {path}")
            return taxonomy
        except FileNotFoundError:
            logger.error(f"分类体系文件不存在: {path}")
            raise AnalyzerError(f"分类体系文件不存在: {path}")
        except json.JSONDecodeError as e:
            logger.error(f"分类体系 JSON 解析失败: {e}")
            raise AnalyzerError(f"分类体系格式错误: {e}")

    def analyze_single(
        self, complaint: ComplaintRecord, max_retries: int = 2
    ) -> List[DeepIntentResult]:
        """
        分析单条投诉，返回深层意图列表

        Args:
            complaint: 投诉记录
            max_retries: 最大重试次数

        Returns:
            List[DeepIntentResult]: 识别出的深层意图列表

        Raises:
            JSONParseError: JSON 解析失败
            AnalyzerError: 分析过程中发生其他错误
        """
        # 构建提示词
        user_prompt = build_user_prompt(
            complaint_text=complaint.text,
            timestamp=complaint.timestamp,
            department=complaint.department,
            taxonomy=self.taxonomy,
        )

        # 调用 LLM 获取分析结果
        raw_response = self.llm_client.analyze(
            text=user_prompt,
            system_prompt=SYSTEM_PROMPT,
        )

        # 解析 JSON 响应
        intents = self._parse_intents_response(raw_response, max_retries)

        return intents

    def _parse_intents_response(
        self, raw_response: str, max_retries: int
    ) -> List[DeepIntentResult]:
        """
        解析 LLM 返回的 JSON 响应

        Args:
            raw_response: LLM 返回的原始字符串
            max_retries: 最大重试次数

        Returns:
            List[DeepIntentResult]: 深层意图列表

        Raises:
            JSONParseError: 解析失败
        """
        # 尝试提取 JSON 部分（处理可能的 markdown 代码块）
        json_str = self._extract_json(raw_response)

        for attempt in range(max_retries + 1):
            try:
                data = json.loads(json_str)
                intents = []

                for intent_data in data.get("intents", []):
                    intents.append(DeepIntentResult(**intent_data))

                if not intents:
                    raise JSONParseError("LLM 响应中未包含有效的意图列表")

                logger.debug(f"成功解析 {len(intents)} 个深层意图")
                return intents

            except json.JSONDecodeError as e:
                if attempt < max_retries:
                    logger.warning(
                        f"JSON 解析失败（第 {attempt + 1} 次）: {e}，准备重试..."
                    )
                    # 尝试修复常见的 JSON 问题
                    json_str = self._fix_common_json_issues(json_str)
                else:
                    logger.error(f"JSON 解析最终失败: {e}")
                    raise JSONParseError(
                        f"无法解析 LLM 响应为有效 JSON: {e}\n"
                        f"原始响应: {raw_response[:500]}"
                    )
            except Exception as e:
                raise AnalyzerError(f"意图解析时发生错误: {e}")

        return []

    def _extract_json(self, text: str) -> str:
        """从响应文本中提取 JSON 部分"""
        text = text.strip()

        # 处理 markdown 代码块包裹的 JSON
        if text.startswith("```"):
            lines = text.split("\n")
            json_lines = []
            in_json_block = False

            for line in lines:
                if line.startswith("```"):
                    in_json_block = not in_json_block
                    continue
                if in_json_block:
                    json_lines.append(line)

            if json_lines:
                return "\n".join(json_lines)

        # 处理可能的 ```json 前缀
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]

        # 去掉末尾的 ```
        if text.endswith("```"):
            text = text[:-3]

        return text.strip()

    def _fix_common_json_issues(self, json_str: str) -> str:
        """
        修复常见的 JSON 问题

        Args:
            json_str: 可能有问题的 JSON 字符串

        Returns:
            str: 修复后的 JSON 字符串
        """
        # 移除尾部的逗号
        json_str = json_str.replace(",}", "}")
        json_str = json_str.replace(",]", "]")

        # 修复单引号为双引号（简单场景）
        # 注意：这个修复比较简单，对于复杂的嵌套结构可能不够
        lines = json_str.split("\n")
        fixed_lines = []
        for line in lines:
            # 跳过注释行
            if "//" in line and not ("\"" in line or "'" in line):
                continue
            fixed_lines.append(line)

        return "\n".join(fixed_lines)

    def analyze_batch(
        self,
        complaints: List[ComplaintRecord],
        progress_callback: Optional[Callable[[int, int, ComplaintAnalysis], None]] = None,
        output_dir: Optional[str] = None,
        resume: bool = True,
    ) -> List[ComplaintAnalysis]:
        """
        批量分析投诉，支持断点续传

        Args:
            complaints: 投诉记录列表
            progress_callback: 进度回调函数，签名: (current: int, total: int, analysis: ComplaintAnalysis)
            output_dir: 输出目录路径，用于保存断点文件
            resume: 是否启用断点续传（默认 True）

        Returns:
            List[ComplaintAnalysis]: 分析结果列表
        """
        from rich.progress import Progress, TaskID

        total = len(complaints)
        results: List[ComplaintAnalysis] = []
        checkpoint_path: Optional[Path] = None
        completed_ids: set = set()

        # 加载断点文件
        if output_dir and resume:
            checkpoint_path = Path(output_dir) / ".checkpoint.json"
            if checkpoint_path.exists():
                try:
                    with open(checkpoint_path, "r", encoding="utf-8") as f:
                        checkpoint_data = json.load(f)
                        completed_ids = set(checkpoint_data.get("completed_ids", []))
                        logger.info(f"从断点恢复：已跳过 {len(completed_ids)} 条已分析投诉")
                except (json.JSONDecodeError, IOError) as e:
                    logger.warning(f"断点文件读取失败，将从头开始: {e}")
                    completed_ids = set()

        # 过滤掉已完成的投诉
        remaining_complaints = [c for c in complaints if c.id not in completed_ids]
        skipped_count = total - len(remaining_complaints)

        logger.info(f"开始批量分析 {len(remaining_complaints)} 条投诉（跳过 {skipped_count} 条已分析）")

        with Progress() as progress:
            task = progress.add_task(
                f"[cyan]正在分析投诉...",
                total=len(remaining_complaints),
            )

            for idx, complaint in enumerate(remaining_complaints):
                try:
                    # 分析单条投诉
                    intents = self.analyze_single(complaint)

                    # 构建分析结果
                    top_intent = max(intents, key=lambda x: x.confidence) if intents else None
                    summary = (
                        f"该投诉主要反映【{top_intent.intent_name_zh}】"
                        if top_intent
                        else "未能识别出明确的深层意图"
                    )

                    analysis = ComplaintAnalysis(
                        complaint_id=complaint.id,
                        original_text=complaint.text,
                        intents=intents,
                        summary=summary,
                    )

                    results.append(analysis)

                    # 保存断点
                    if output_dir:
                        self._save_checkpoint(
                            output_dir=output_dir,
                            completed_ids=completed_ids | {complaint.id},
                            results=results,
                        )

                    # 触发进度回调
                    if progress_callback:
                        progress_callback(idx + 1, len(remaining_complaints), analysis)

                    # 更新进度
                    progress.update(task, advance=1)
                    logger.debug(
                        f"已完成 {idx + 1}/{len(remaining_complaints)}: {complaint.id}"
                    )

                except JSONParseError as e:
                    logger.error(
                        f"投诉 {complaint.id} 分析失败（JSON解析错误）: {e}"
                    )
                    # 记录失败但继续处理下一条
                    results.append(
                        ComplaintAnalysis(
                            complaint_id=complaint.id,
                            original_text=complaint.text,
                            intents=[],
                            summary=f"分析失败: {str(e)[:50]}",
                        )
                    )
                    progress.update(task, advance=1)

                except Exception as e:
                    logger.error(f"投诉 {complaint.id} 分析失败: {e}")
                    results.append(
                        ComplaintAnalysis(
                            complaint_id=complaint.id,
                            original_text=complaint.text,
                            intents=[],
                            summary=f"分析失败: {str(e)[:50]}",
                        )
                    )
                    progress.update(task, advance=1)

        successful = sum(1 for r in results if r.intents)
        logger.info(
            f"批量分析完成: 成功 {successful}/{len(remaining_complaints)} 条"
        )

        # 清理断点文件
        if checkpoint_path and checkpoint_path.exists():
            checkpoint_path.unlink()
            logger.debug("已清理断点文件")

        return results

    def _save_checkpoint(
        self,
        output_dir: str,
        completed_ids: set,
        results: List[ComplaintAnalysis],
    ) -> None:
        """保存断点数据"""
        checkpoint_path = Path(output_dir) / ".checkpoint.json"
        checkpoint_data = {
            "completed_ids": list(completed_ids),
            "results": [r.model_dump(mode="json") for r in results],
        }
        try:
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
        except IOError as e:
            logger.warning(f"断点保存失败: {e}")
