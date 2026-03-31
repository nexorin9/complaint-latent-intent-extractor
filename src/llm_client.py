"""LLM 客户端封装 - 调用 OpenAI API 进行深层意图分析"""

import json
import logging
from typing import Optional

from openai import OpenAI, RateLimitError, AuthenticationError, APIError
from openai.types.chat import ChatCompletion

from config.settings import get_settings

logger = logging.getLogger(__name__)


class LLMClientError(Exception):
    """LLM 客户端异常"""
    pass


class ChatGPTClient:
    """OpenAI ChatGPT 客户端封装"""

    # DRY_RUN 模式下预设的模拟深层意图结果
    DRY_RUN_RESULTS = {
        "intents": [
            {
                "intent_id": 0,
                "intent_name_zh": "过度医疗感",
                "confidence": 0.85,
                "evidence": "医生让我做了很多检查，感觉是在浪费钱",
                "latent_unsaid_text": "患者希望医生的诊疗决策能更透明，避免不必要的经济负担"
            },
            {
                "intent_id": 1,
                "intent_name_zh": "尊严感缺失",
                "confidence": 0.72,
                "evidence": "护士态度很差，吼我",
                "latent_unsaid_text": "患者希望得到基本的人格尊重和耐心沟通"
            },
            {
                "intent_id": 2,
                "intent_name_zh": "信息不对称",
                "confidence": 0.68,
                "evidence": "医生没说清楚这个药有什么副作用",
                "latent_unsaid_text": "患者希望获得充分知情同意，了解决策背后的原因"
            },
            {
                "intent_id": 3,
                "intent_name_zh": "等待焦虑",
                "confidence": 0.90,
                "evidence": "等了2个小时才看到病",
                "latent_unsaid_text": "患者希望就医流程更高效，减少无谓等待"
            },
            {
                "intent_id": 4,
                "intent_name_zh": "流程缺陷",
                "confidence": 0.75,
                "evidence": "挂号缴费拿药要跑三个地方，太麻烦了",
                "latent_unsaid_text": "患者希望医院流程更便捷，减少折返跑"
            },
            {
                "intent_id": 5,
                "intent_name_zh": "期望落差",
                "confidence": 0.60,
                "evidence": "说好，专家根本没来",
                "latent_unsaid_text": "患者希望承诺与实际一致，不希望期望落空"
            }
        ]
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.3,
        dry_run: bool = False,
        settings=None,
    ):
        """初始化 LLM 客户端

        Args:
            api_key: OpenAI API Key（可选）
            model: 模型名称（可选）
            temperature: 温度参数（可选）
            dry_run: 是否干运行（可选）
            settings: 配置对象（可选，若提供则优先使用）
        """
        if settings is not None:
            self.settings = settings
        else:
            s = get_settings()
            self.settings = type('Settings', (), {
                'OPENAI_API_KEY': api_key or s.OPENAI_API_KEY or "",
                'MODEL': model or s.MODEL or "gpt-4o-mini",
                'TEMPERATURE': temperature,
                'DRY_RUN': dry_run,
            })()
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        """延迟初始化 OpenAI 客户端"""
        if self._client is None:
            if not self.settings.OPENAI_API_KEY:
                raise LLMClientError(
                    "OPENAI_API_KEY 未设置，请检查 .env 文件或设置环境变量"
                )
            self._client = OpenAI(api_key=self.settings.OPENAI_API_KEY)
        return self._client

    def analyze(self, text: str, system_prompt: str) -> str:
        """调用 LLM 分析文本

        Args:
            text: 用户投诉文本
            system_prompt: 系统提示词

        Returns:
            LLM 返回的响应文本

        Raises:
            LLMClientError: API 调用失败时抛出
        """
        # DRY_RUN 模式：返回预设结果
        if self.settings.DRY_RUN:
            logger.info("DRY_RUN 模式：返回预设模拟结果")
            return json.dumps(self.DRY_RUN_RESULTS, ensure_ascii=False)

        try:
            response = self.client.chat.completions.create(
                model=self.settings.MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                temperature=self.settings.TEMPERATURE,
            )
            return self._extract_content(response)
        except RateLimitError as e:
            logger.error(f"API 速率限制: {e}")
            raise LLMClientError(
                f"API 速率限制，请稍后重试。错误详情: {str(e)}\n"
                "提示：可设置 DRY_RUN=true 以干运行模式测试"
            )
        except AuthenticationError as e:
            logger.error(f"API 认证失败: {e}")
            raise LLMClientError(
                f"API 认证失败，请检查 API Key 是否正确。错误详情: {str(e)}"
            )
        except APIError as e:
            logger.error(f"API 错误: {e}")
            raise LLMClientError(
                f"API 调用出错，请重试。错误详情: {str(e)}"
            )
        except Exception as e:
            logger.error(f"未知错误: {e}")
            raise LLMClientError(f"发生未知错误: {str(e)}")

    def _extract_content(self, response: ChatCompletion) -> str:
        """从 API 响应中提取内容"""
        if not response.choices:
            raise LLMClientError("API 响应为空")
        return response.choices[0].message.content

    def handle_api_error(self, error: Exception) -> str:
        """处理 API 错误，返回友好错误信息

        Args:
            error: 捕获的异常

        Returns:
            友好错误信息
        """
        if isinstance(error, RateLimitError):
            return "请求过于频繁，请稍后再试"
        elif isinstance(error, AuthenticationError):
            return "API 密钥无效，请检查配置"
        elif isinstance(error, APIError):
            return f"API 服务异常: {str(error)}"
        else:
            return f"发生错误: {str(error)}"
