"""患者投诉深层意图提取器 - 主程序入口

整合数据加载 → 深层意图分析 → 改进建议生成 → HTML 报告全流程。
支持 DRY_RUN 环境变量启用模拟模式（不调用真实 API）。
"""

import logging
import os
import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.logging_config import setup_logging
from src.data_loader import load_complaints, DataLoaderError
from src.analyzer import ComplaintAnalyzer, AnalyzerError, JSONParseError
from src.recommender import RecommendationEngine
from src.report_generator import generate_html_report, ReportGeneratorError
from src.llm_client import ChatGPTClient
from src.models import AnalysisReport, HighRiskComplaint
from config.settings import get_settings


def run_analysis(
    input_file: str,
    output_dir: str,
    model: str = None,
    api_key: str = None,
    dry_run: bool = None,
    verbose: bool = False,
    resume: bool = None,
) -> int:
    """
    执行完整分析流程

    Args:
        input_file: 输入投诉数据文件路径
        output_dir: 输出目录路径
        model: 使用的模型（可选）
        api_key: OpenAI API Key（可选）
        dry_run: 是否启用干运行模式（可选）
        verbose: 是否启用 verbose 日志
        resume: 是否启用断点续传（可选）

    Returns:
        int: 0 表示成功，非 0 表示失败
    """
    # 设置日志
    setup_logging(verbose=verbose)

    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("患者投诉深层意图提取器")
    logger.info("=" * 60)

    # 加载配置
    settings = get_settings()

    # 支持 DRY_RUN 环境变量
    env_dry_run = os.environ.get("DRY_RUN", "").lower()
    if env_dry_run in ("1", "true", "yes"):
        if dry_run is None:
            dry_run = True
            logger.info("通过 DRY_RUN 环境变量启用模拟模式")

    # 合并 CLI 参数和配置
    if api_key:
        settings.OPENAI_API_KEY = api_key
        logger.info(f"使用 CLI 提供的 API Key（模型: {model or settings.MODEL}）")
    elif settings.OPENAI_API_KEY:
        logger.info(f"使用 .env 中的 API Key（模型: {settings.MODEL}）")
    else:
        logger.warning("未设置 API Key，将使用 DRY_RUN 模式")

    # 处理 dry_run 参数
    if dry_run is True:
        settings.DRY_RUN = True
    elif dry_run is False:
        settings.DRY_RUN = False
    # 否则保持 .env 中的设置

    if settings.DRY_RUN:
        logger.info("DRY_RUN 模式: 使用模拟 LLM 输出，不调用真实 API")

    # 处理 resume 参数
    if resume is False:
        do_resume = False
    elif resume is True:
        do_resume = True
    else:
        # 智能检测：检查是否存在 checkpoint 文件
        checkpoint_path = Path(output_dir) / ".checkpoint.json"
        do_resume = checkpoint_path.exists()

    if do_resume:
        logger.info("检测到断点文件，将从上次中断处继续")

    # 确保输出目录存在
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"输出目录: {output_path.absolute()}")

    try:
        # Step 1: 加载投诉数据
        logger.info(f"加载投诉数据: {input_file}")
        complaints = load_complaints(input_file)
        logger.info(f"成功加载 {len(complaints)} 条投诉记录")

        if not complaints:
            logger.warning("没有找到有效的投诉记录")
            return 1

        # Step 2: 初始化分析器
        logger.info("初始化分析器...")
        taxonomy_path = project_root / "config" / "deep_intent_taxonomy.json"

        llm_client = ChatGPTClient(
            api_key=settings.OPENAI_API_KEY or None,
            model=model or settings.MODEL,
            temperature=settings.TEMPERATURE,
            dry_run=settings.DRY_RUN,
        )

        analyzer = ComplaintAnalyzer(
            taxonomy_path=str(taxonomy_path),
            llm_client=llm_client,
        )

        # Step 3: 批量分析
        logger.info("开始批量分析...")
        analyses = analyzer.analyze_batch(complaints)

        successful_count = sum(1 for a in analyses if a.intents)
        logger.info(f"分析完成: 成功 {successful_count}/{len(analyses)} 条")

        # Step 4: 构建分析报告
        logger.info("构建分析报告...")

        # 计算意图分布
        intent_distribution: dict = {}
        intent_distribution_detail: dict = {}
        high_risk_complaints: list = []
        department_stats: dict = {}

        for analysis in analyses:
            # 统计科室
            dept = getattr(analysis, 'department', None) or "未知"
            dept_key = str(dept) if dept else "未知"
            department_stats[dept_key] = department_stats.get(dept_key, 0) + 1

            # 收集高风险投诉（任何意图置信度 >= 0.7）
            if analysis.intents and any(intent.confidence >= 0.7 for intent in analysis.intents):
                top_intent = max(analysis.intents, key=lambda x: x.confidence)
                risk_score = top_intent.confidence
                high_risk_complaints.append(HighRiskComplaint(
                    complaint_id=analysis.complaint_id,
                    original_text=analysis.original_text,
                    department=dept_key,
                    top_intent=top_intent.intent_name_zh,
                    top_confidence=top_intent.confidence,
                    all_intents=analysis.intents,
                    risk_score=risk_score,
                ))

            # 统计意图分布
            for intent in analysis.intents:
                name = intent.intent_name_zh
                intent_distribution[name] = intent_distribution.get(name, 0) + 1
                if name not in intent_distribution_detail:
                    intent_distribution_detail[name] = []
                intent_distribution_detail[name].append({
                    "confidence": intent.confidence,
                    "evidence": intent.evidence,
                })

        # 计算每个意图的平均置信度
        computed_intent_detail: dict = {}
        for name, items in intent_distribution_detail.items():
            count = len(items)
            avg_confidence = sum(item["confidence"] for item in items) / count if count > 0 else 0.0
            computed_intent_detail[name] = {
                "count": count,
                "avg_confidence": round(avg_confidence, 3),
            }
        intent_distribution_detail = computed_intent_detail

        # 构建报告对象
        from datetime import datetime
        analysis_report = AnalysisReport(
            total_complaints=len(complaints),
            analyzed_count=successful_count,
            intent_distribution=intent_distribution,
            intent_distribution_detail=intent_distribution_detail,
            high_risk_complaints=high_risk_complaints,
            recommendations=[],  # 先占位，下一步生成
            department_stats=department_stats,
            generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_used=model or settings.MODEL,
        )

        # Step 5: 生成改进建议
        logger.info("生成改进建议...")
        recommender = RecommendationEngine(llm_client=llm_client)
        recommendations = recommender.generate_recommendations(analysis_report)
        analysis_report.recommendations = recommendations
        logger.info(f"生成了 {len(recommendations)} 条改进建议")

        # Step 6: 生成 HTML 报告
        logger.info("生成 HTML 报告...")
        html_output = output_path / "complaint_analysis_report.html"
        report_path = generate_html_report(analysis_report, str(html_output))
        logger.info(f"报告已保存: {report_path}")

        # 清理 checkpoint 文件（如存在）
        checkpoint_file = output_path / ".checkpoint.json"
        if checkpoint_file.exists():
            checkpoint_file.unlink()
            logger.debug("已清理断点文件")

        # 打印摘要
        logger.info("=" * 60)
        logger.info("分析完成!")
        logger.info(f"  总投诉数: {len(complaints)}")
        logger.info(f"  成功分析: {successful_count}")
        logger.info(f"  高风险投诉: {len(high_risk_complaints)}")
        logger.info(f"  生成建议: {len(recommendations)} 条")
        logger.info(f"  报告路径: {report_path}")
        logger.info("=" * 60)

        return 0

    except DataLoaderError as e:
        logger.error(f"数据加载失败: {e}")
        logger.info(f"提示: 请检查输入文件是否存在且格式正确")
        logger.info(f"详细日志请查看: {Path('logs/app.log').absolute()}")
        return 1

    except (AnalyzerError, JSONParseError) as e:
        logger.error(f"分析失败: {e}")
        logger.info(f"提示: 如果是 API 问题，请检查 API Key 是否有效")
        logger.info(f"详细日志请查看: {Path('logs/app.log').absolute()}")
        return 1

    except ReportGeneratorError as e:
        logger.error(f"报告生成失败: {e}")
        logger.info(f"详细日志请查看: {Path('logs/app.log').absolute()}")
        return 1

    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        logger.info("已保存断点，下次运行时使用 --resume 继续")
        return 130

    except Exception as e:
        logger.exception(f"发生未预期的错误: {e}")
        logger.info(f"详细日志请查看: {Path('logs/app.log').absolute()}")
        return 1


def main() -> int:
    """
    主入口函数

    Returns:
        int: 退出码
    """
    import argparse

    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="患者投诉深层意图提取器 - 用 LLM 分析患者投诉的深层意图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --input data/sample_complaints.csv --output ./output
  python main.py --input data/complaints.csv --dry-run
  DRY_RUN=true python main.py --input data/complaints.csv
        """,
    )

    parser.add_argument(
        "--input", "-i",
        required=True,
        help="输入投诉数据文件路径（支持 CSV 或 TXT 格式）",
    )

    parser.add_argument(
        "--output", "-o",
        default="./output",
        help="输出目录路径（默认: ./output）",
    )

    parser.add_argument(
        "--model",
        help="使用的模型（默认从 .env 或设置读取）",
    )

    parser.add_argument(
        "--api-key",
        help="OpenAI API Key（优先使用，覆写 .env 中的设置）",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="启用干运行模式（使用模拟数据，不调用真实 API）",
    )

    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        help="禁用干运行模式（强制调用真实 API）",
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="开启 DEBUG 日志（详细输出）",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        default=None,
        help="从断点继续（默认: 智能检测）",
    )

    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="禁用断点续传（从头开始）",
    )

    args = parser.parse_args()

    return run_analysis(
        input_file=args.input,
        output_dir=args.output,
        model=args.model,
        api_key=args.api_key,
        dry_run=True if args.dry_run else (False if args.no_dry_run else None),
        verbose=args.verbose,
        resume=True if args.resume else (False if args.no_resume else None),
    )


if __name__ == "__main__":
    sys.exit(main())
