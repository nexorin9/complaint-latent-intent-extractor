# Complaint Latent Intent Extractor

Use LLM for deep sentiment analysis on patient complaint texts, identifying implicit expectations/dissatisfaction categories that patients don't explicitly express, generating a "Behind the Complaint" analysis report to help hospitals discover systematic service deficiencies.

> **Core Value**: Patient complaints often don't directly express the real dissatisfaction — "waited 2 hours" may hide a loss of dignity, "doctor spoke too fast" may indicate information asymmetry. This tool uses LLM deep analysis to identify the 6 categories of latent intents implicit in complaint texts.

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Input Format](#input-format)
- [Output Report](#output-report)
- [Environment Variables](#environment-variables)
- [Use Cases](#use-cases)
- [Technical Architecture](#technical-architecture)

## Features

- **6 Categories of Latent Intent Recognition**: Over-medicalization, Loss of Dignity, Information Asymmetry, Wait Anxiety, Process Defects, Expectation Gap
- **Visual HTML Report**: Intent distribution pie chart, high-risk complaint ranking, department analysis, time trends
- **Resume Support**: Continue analysis after Ctrl+C interruption
- **Batch Processing**: Support CSV/TXT format complaint data
- **DRY_RUN Mode**: Experience the full workflow without API Key

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Usage

```bash
# Standard mode
python main.py --input data/sample_complaints.csv --output ./output

# DRY_RUN mode (no API Key required)
python main.py --input data/sample_complaints.csv --output ./output --dry-run

# Resume interrupted analysis
python main.py --input data/sample_complaints.csv --output ./output --resume
```

## Input Format

### CSV Format
```csv
id,text,timestamp,department
1,等了两个小时才看上病,2024-01-15 09:30,门诊部
2,医生说得太快了根本听不懂,2024-01-15 10:45,心内科
```

### TXT Format
One complaint text per line.

## Output Report

The generated HTML report includes:

- **Intent Distribution Pie Chart**: Proportion of each latent intent category
- **High-Risk Complaint Ranking**: Suspicious risk points sorted by confidence
- **Department Analysis**: Complaint distribution by department
- **Improvement Suggestions**: Actionable suggestions for frequent intent patterns

## Environment Variables

| Variable | Description | Default |
|------|------|--------|
| OPENAI_API_KEY | OpenAI API Key | - |
| MODEL | Model name | gpt-4o-mini |
| TEMPERATURE | Generation temperature | 0.3 |
| DRY_RUN | Enable simulation mode | false |

## Use Cases

- Hospital Complaint Management Center
- Quality Control / Medical Affairs Department
- Hospital Infection Control / Nursing Department
- Hospital Management

## Technical Architecture

```
complaint-latent-intent-extractor/
├── config/          # Classification system configuration
├── data/            # Sample data
├── src/             # Source code
│   ├── models.py    # Data models
│   ├── analyzer.py  # Analysis engine
│   ├── llm_client.py
│   └── report_generator.py
├── templates/       # HTML templates
├── tests/           # Unit tests
└── scripts/         # Demo scripts
```

## License

This project is open source under MIT License, see [LICENSE](LICENSE) file.

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
