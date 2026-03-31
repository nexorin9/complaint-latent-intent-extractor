"""数据加载模块 - 支持 CSV 和 TXT 格式的投诉数据"""

import os
from datetime import datetime
from typing import List
from pathlib import Path

import pandas as pd

from .models import ComplaintRecord


class DataLoaderError(Exception):
    """数据加载异常"""
    pass


class EncodingError(DataLoaderError):
    """编码错误"""
    pass


class ValidationError(DataLoaderError):
    """字段验证错误"""
    pass


def _try_read_csv(path: str) -> pd.DataFrame:
    """尝试多种编码读取 CSV 文件"""
    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "gb18030"]

    for encoding in encodings:
        try:
            df = pd.read_csv(path, encoding=encoding)
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            raise DataLoaderError(f"CSV 文件读取失败: {e}")

    raise EncodingError(f"无法使用任何已知编码读取文件: {path}")


def _validate_complaint_record(record: dict, index: int) -> None:
    """验证投诉记录必需字段"""
    required_fields = ["id", "text", "timestamp", "department"]
    missing = [f for f in required_fields if f not in record or record[f] is None]

    if missing:
        raise ValidationError(
            f"第 {index + 1} 条记录缺少必需字段: {', '.join(missing)}"
        )

    if not record.get("text") or not str(record["text"]).strip():
        raise ValidationError(f"第 {index + 1} 条记录的投诉文本为空")


def load_complaints_csv(path: str) -> List[ComplaintRecord]:
    """
    从 CSV 文件加载投诉数据

    Args:
        path: CSV 文件路径

    Returns:
        List[ComplaintRecord]: 投诉记录列表

    Raises:
        DataLoaderError: 文件不存在或读取失败
        EncodingError: 编码错误
        ValidationError: 必需字段缺失或无效
    """
    if not os.path.exists(path):
        raise DataLoaderError(f"文件不存在: {path}")

    try:
        df = _try_read_csv(path)
    except EncodingError:
        raise
    except Exception as e:
        raise DataLoaderError(f"CSV 文件读取失败: {e}")

    if df.empty:
        raise DataLoaderError("CSV 文件为空")

    # 检查列名
    required_columns = ["id", "text", "timestamp", "department"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValidationError(f"CSV 文件缺少必需列: {', '.join(missing_columns)}")

    records = []
    for index, row in df.iterrows():
        try:
            record_dict = {
                "id": str(row["id"]),
                "text": str(row["text"]),
                "timestamp": str(row["timestamp"]),
                "department": str(row["department"]),
            }
            _validate_complaint_record(record_dict, index)
            records.append(ComplaintRecord(**record_dict))
        except Exception as e:
            raise ValidationError(f"第 {index + 1} 条记录验证失败: {e}")

    return records


def load_complaints_txt(path: str, default_department: str = "未知科室") -> List[ComplaintRecord]:
    """
    从 TXT 文件加载投诉数据（每行视为一条投诉文本）

    Args:
        path: TXT 文件路径
        default_department: 当无法解析科室信息时的默认值

    Returns:
        List[ComplaintRecord]: 投诉记录列表

    Raises:
        DataLoaderError: 文件不存在或读取失败
    """
    if not os.path.exists(path):
        raise DataLoaderError(f"文件不存在: {path}")

    encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "gb18030"]
    content = None

    for encoding in encodings:
        try:
            with open(path, "r", encoding=encoding) as f:
                content = f.readlines()
            break
        except UnicodeDecodeError:
            continue
        except Exception as e:
            raise DataLoaderError(f"TXT 文件读取失败: {e}")

    if content is None:
        raise EncodingError(f"无法使用任何已知编码读取文件: {path}")

    records = []
    base_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for index, line in enumerate(content):
        text = line.strip()
        if not text:
            continue

        record_dict = {
            "id": f"txt_{index + 1}",
            "text": text,
            "timestamp": base_timestamp,
            "department": default_department,
        }

        try:
            records.append(ComplaintRecord(**record_dict))
        except Exception as e:
            raise ValidationError(f"第 {index + 1} 条记录验证失败: {e}")

    if not records:
        raise DataLoaderError("TXT 文件中没有有效的投诉记录")

    return records


def get_file_type(path: str) -> str:
    """根据文件扩展名判断文件类型"""
    ext = Path(path).suffix.lower()
    if ext == ".csv":
        return "csv"
    elif ext in [".txt", ".log"]:
        return "txt"
    else:
        return "unknown"


def load_complaints(path: str, default_department: str = "未知科室") -> List[ComplaintRecord]:
    """
    自动识别文件类型并加载投诉数据

    Args:
        path: 文件路径（支持 CSV 和 TXT）
        default_department: TXT 文件的默认科室

    Returns:
        List[ComplaintRecord]: 投诉记录列表
    """
    file_type = get_file_type(path)

    if file_type == "csv":
        return load_complaints_csv(path)
    elif file_type == "txt":
        return load_complaints_txt(path, default_department)
    else:
        raise DataLoaderError(f"不支持的文件类型: {path}，仅支持 CSV 和 TXT 文件")
