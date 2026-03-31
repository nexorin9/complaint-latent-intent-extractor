import os
from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置，从 .env 文件读取"""

    OPENAI_API_KEY: str = Field(default="", description="OpenAI API Key")
    MODEL: str = Field(default="gpt-4o-mini", description="使用的模型")
    TEMPERATURE: float = Field(default=0.3, ge=0.0, le=2.0, description="LLM 温度参数")
    DRY_RUN: bool = Field(default=False, description="是否启用干运行模式（不调用真实API）")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """获取配置单例（带缓存）"""
    return Settings()
