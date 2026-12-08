"""
MiniMax Native transformation config - handles the first-party /v1/text/chatcompletion_v2 API
"""

from collections.abc import Mapping
from typing import Final

import litellm
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam


class MinimaxNativeChatConfig(OpenAIGPTConfig):
    """
    Configuration for MiniMax's native chat API.
    Endpoint: /v1/text/chatcompletion_v2
    """

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key or get_secret_str("MINIMAX_API_KEY") or litellm.api_key

    @staticmethod
    def get_api_base(
        api_base: str | None = None,
    ) -> str:
        # Root base for native API
        return api_base or get_secret_str("MINIMAX_API_BASE") or "https://api.minimax.io"

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        stream: bool | None = None,
    ) -> str:
        base_url: Final = self.get_api_base(api_base=api_base).rstrip("/")
        if base_url.endswith("/v1"):
            return join_api_base(base_url, "text/chatcompletion_v2")
        if base_url.endswith("/v1/text/chatcompletion_v2"):
            return base_url
        return join_api_base(base_url, "v1/text/chatcompletion_v2")

    def get_supported_openai_params(self, model: str) -> list[str]:
        # MiniMax native supports mask_sensitive_info and standard OpenAI params
        return [*super().get_supported_openai_params(model=model), "mask_sensitive_info"]

    def remove_cache_control_flag_from_messages_and_tools(
        self,
        model: str,
        messages: list[AllMessageValues],
        tools: list[ChatCompletionToolParam] | None = None,
    ) -> tuple[list[AllMessageValues], list[ChatCompletionToolParam] | None]:
        # Preserve cache_control
        return messages, tools
