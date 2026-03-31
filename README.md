# 投诉深层意图提取器

用 LLM 对患者投诉文本做深层情感分析，识别患者未明确表达但隐含的期望/不满类别，生成「投诉背后」分析报告，帮助医院发现系统性服务缺陷。

> **核心价值**：患者投诉往往不会直接说出真正的不满——「等了 2 小时」背后可能是尊严感缺失，「医生说得太快」背后可能是信息不对称。本工具通过 LLM 深层分析，挖掘投诉文本中隐含的 6 类深层意图。

## 目录

- [项目简介](#项目简介)
- [功能特性](#功能特性)
- [安装步骤](#安装步骤)
- [使用方法](#使用方法)
- [输入格式](#输入格式)
- [输出报告说明](#输出报告说明)
- [环境变量](#环境变量)
- [适用场景](#适用场景)
- [技术架构](#技术架构)

## 功能特性

- **6 类深层意图识别**：过度医疗感、尊严感缺失、信息不对称、等待焦虑、流程缺陷、期望落差
- **可视化 HTML 报告**：意图分布饼图、高风险投诉排序、科室分析、时间趋势
- **断点续传**：支持 Ctrl+C 中断后继续分析
- **批量处理**：支持 CSV/TXT 格式投诉数据
- **DRY_RUN 模式**：无需 API Key 即可体验完整流程

## 安装步骤

```bash
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env 填入您的 OPENAI_API_KEY
```

## 使用方法

```bash
# 标准模式
python main.py --input data/sample_complaints.csv --output ./output

# DRY_RUN 模式（无需 API Key）
python main.py --input data/sample_complaints.csv --output ./output --dry-run

# 断点续传
python main.py --input data/sample_complaints.csv --output ./output --resume
```

## 输入格式

### CSV 格式
```csv
id,text,timestamp,department
1,等了两个小时才看上病,2024-01-15 09:30,门诊部
2,医生说得太快了根本听不懂,2024-01-15 10:45,心内科
```

### TXT 格式
每行一条投诉文本。

## 输出报告说明

生成的 HTML 报告包含：

- **意图分布饼图**：各类深层意图占比
- **高风险投诉排序**：按置信度排序的可疑风险点
- **科室分析**：各科室投诉分布
- **改进建议**：针对高频意图的可操作建议

## 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| OPENAI_API_KEY | OpenAI API 密钥 | - |
| MODEL | 模型名称 | gpt-4o-mini |
| TEMPERATURE | 生成温度 | 0.3 |
| DRY_RUN | 是否启用模拟模式 | false |

## 适用场景

- 医院投诉管理中心
- 质控科 / 医务科
- 院感科 / 护理部
- 医院管理层

## 技术架构

```
complaint-latent-intent-extractor/
├── config/          # 分类体系配置
├── data/            # 示例数据
├── src/             # 源代码
│   ├── models.py    # 数据模型
│   ├── analyzer.py  # 分析引擎
│   ├── llm_client.py
│   └── report_generator.py
├── templates/       # HTML 模板
├── tests/           # 单元测试
└── scripts/         # 演示脚本
```

## License

本项目基于 MIT License 开源，详见 [LICENSE](LICENSE) 文件。

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAUqvbWW92zabJdCmN3CSwpsVM6sd` |
