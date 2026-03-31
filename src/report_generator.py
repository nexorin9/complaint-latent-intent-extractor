"""HTML 报告生成器 - 生成可视化分析报告"""

import logging
import os
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .models import AnalysisReport

logger = logging.getLogger(__name__)


class ReportGeneratorError(Exception):
    """报告生成器异常"""
    pass


def get_template_dir() -> Path:
    """获取模板目录路径"""
    # 相对于当前文件位置计算模板目录
    current_file = Path(__file__).resolve()
    project_root = current_file.parent.parent
    template_dir = project_root / "templates"
    return template_dir


def generate_html_report(
    analysis_report: AnalysisReport,
    output_path: str,
    template_name: str = "report_template.html",
) -> str:
    """
    生成 HTML 分析报告

    Args:
        analysis_report: 分析报告数据模型
        output_path: 输出 HTML 文件路径
        template_name: 模板文件名

    Returns:
        str: 生成的 HTML 文件路径

    Raises:
        ReportGeneratorError: 报告生成失败
    """
    template_dir = get_template_dir()

    if not template_dir.exists():
        raise ReportGeneratorError(f"模板目录不存在: {template_dir}")

    try:
        # 初始化 Jinja2 环境
        env = Environment(
            loader=FileSystemLoader(template_dir, encoding="utf-8"),
            autoescape=select_autoescape(["html", "xml"]),
        )

        # 添加自定义过滤器
        env.filters["tojson"] = lambda v: v  # 避免重复 JSON 序列化

        # 加载模板
        template = env.get_template(template_name)

        # 准备模板数据
        intent_distribution = analysis_report.intent_distribution or {}
        intent_distribution_detail = analysis_report.intent_distribution_detail or {}
        high_risk_complaints = analysis_report.high_risk_complaints or []
        department_stats = analysis_report.department_stats or {}
        recommendations = analysis_report.recommendations or []

        # 渲染模板
        html_content = template.render(
            generated_at=analysis_report.generated_at,
            model_used=analysis_report.model_used,
            total_complaints=analysis_report.total_complaints,
            analyzed_count=analysis_report.analyzed_count,
            intent_distribution=intent_distribution,
            intent_distribution_detail=intent_distribution_detail,
            high_risk_complaints=high_risk_complaints,
            department_stats=department_stats,
            recommendations=recommendations,
        )

        # 确保输出目录存在
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # 写入 HTML 文件
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)

        logger.info(f"HTML 报告已生成: {output_file.absolute()}")
        return str(output_file.absolute())

    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        raise ReportGeneratorError(f"生成 HTML 报告时出错: {e}")


def generate_intent_distribution_chart_data(
    analysis_report: AnalysisReport,
) -> dict:
    """
    生成意图分布图表数据（供其他用途）

    Args:
        analysis_report: 分析报告数据模型

    Returns:
        dict: 包含 labels, values, colors 的字典
    """
    intent_colors = {
        "过度医疗感": "#ef4444",
        "尊严感缺失": "#f97316",
        "信息不对称": "#eab308",
        "等待焦虑": "#22c55e",
        "流程缺陷": "#06b6d4",
        "期望落差": "#8b5cf6",
    }

    distribution = analysis_report.intent_distribution or {}
    labels = list(distribution.keys())
    values = list(distribution.values())
    colors = [intent_colors.get(label, "#6b7280") for label in labels]

    return {
        "labels": labels,
        "values": values,
        "colors": colors,
    }


def generate_department_chart_data(analysis_report: AnalysisReport) -> dict:
    """
    生成科室分布图表数据

    Args:
        analysis_report: 分析报告数据模型

    Returns:
        dict: 科室统计数据
    """
    dept_stats = analysis_report.department_stats or {}
    sorted_depts = sorted(dept_stats.items(), key=lambda x: x[1], reverse=True)

    return {
        "labels": [d[0] for d in sorted_depts],
        "values": [d[1] for d in sorted_depts],
    }
