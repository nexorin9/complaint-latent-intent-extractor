"""日志配置模块 - 统一管理应用日志输出"""

import logging
import sys
from pathlib import Path


def setup_logging(verbose: bool = False) -> None:
    """
    配置应用日志系统

    Args:
        verbose: 是否启用 verbose 模式（DEBUG 级别输出到控制台）
    """
    # 确保 logs 目录存在
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    # 日志文件路径
    log_file = log_dir / "app.log"

    # 定义日志格式
    file_formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_formatter = logging.Formatter(
        fmt="%(levelname)s: %(message)s",
    )

    # 获取根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # 文件日志始终记录 DEBUG

    # 清除已有的 handlers（避免重复）
    root_logger.handlers.clear()

    # 文件 handler - 始终写入 DEBUG 级别到 logs/app.log
    file_handler = logging.FileHandler(
        log_file,
        mode="a",
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    # 设置第三方库日志级别（减少噪音）
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("charset_normalizer").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # 记录启动信息
    level_str = "DEBUG" if verbose else "INFO"
    root_logger.info(f"日志系统已初始化 (控制台: {level_str}, 文件: DEBUG -> {log_file})")
