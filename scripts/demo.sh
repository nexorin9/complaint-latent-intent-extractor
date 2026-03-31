#!/bin/bash
# 投诉深层意图提取器 - 演示脚本（DRY_RUN 模式）
# 使用模拟数据，无需 API Key

echo "================================================"
echo "患者投诉深层意图提取器 - DRY_RUN 演示"
echo "================================================"
echo ""

# 设置 DRY_RUN 环境变量
export DRY_RUN=true

# 运行分析
python main.py --input data/sample_complaints.csv --output ./output --dry-run

echo ""
echo "================================================"
echo "演示完成！请查看 output/complaint_analysis_report.html"
echo "================================================"
