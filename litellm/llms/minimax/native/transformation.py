"""
MiniMax Native transformation config - handles the first-party /v1/text/chatcompletion_v2 API
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

import httpx

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PaymentRequiredError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.openai.chat.gpt_transformation import OpenAIGPTConfig
from litellm.llms.openai.common_utils import OpenAIError
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as _LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer
    from litellm.types.utils import ModelResponse

    LiteLLMLoggingObj = _LiteLLMLoggingObj
else:
    LiteLLMLoggingObj = Any

# MiniMax reports failures in the body of a 200 response, as
# base_resp.status_code / base_resp.status_msg, and the numeric code is the
# only thing that says WHICH failure it was.
_MINIMAX_ERROR_STATUS: Final[Mapping[int, int]] = {
    1000: 500,
    1001: 408,
    1002: 429,
    1004: 401,
    1008: 402,
    1013: 429,
    1024: 500,
    1026: 400,
    1027: 400,
    1033: 500,
    1039: 400,
    2013: 400,
}


def _minimax_error_from_body(body: Mapping[str, object]) -> tuple[int, str] | None:
    """Return (status_code, message) when the body carries a MiniMax failure."""
    base_resp = body.get("base_resp")
    if not isinstance(base_resp, Mapping):
        return None
    raw_code = base_resp.get("status_code")
    if raw_code is None:
        return None
    try:
        code = int(raw_code)
    except (TypeError, ValueError):
        return None
    if code == 0:
        return None
    status_msg = base_resp.get("status_msg")
    message = str(status_msg) if status_msg else f"MiniMax error {code}"
    return _MINIMAX_ERROR_STATUS.get(code, 500), f"{message} ({code})"


def _raise_minimax_error(status_code: int, message: str, model: str, response: httpx.Response) -> None:
    # The upstream response carries HTTP 200 (the failure is in the body), and
    # litellm's exception classes read status_code off the response, so hand
    # them a response that reports the real status.
    failure_response = httpx.Response(
        status_code=status_code,
        content=response.content,
        request=response.request,
    )
    if status_code == 401:
        raise AuthenticationError(message=message, model=model, llm_provider="minimax_native", response=failure_response)
    if status_code == 402:
        raise PaymentRequiredError(message=message, model=model, llm_provider="minimax_native", response=failure_response)
    if status_code == 408:
        raise Timeout(message=message, model=model, llm_provider="minimax_native", response=failure_response)
    if status_code == 429:
        raise RateLimitError(message=message, model=model, llm_provider="minimax_native", response=failure_response)
    if status_code == 400:
        raise BadRequestError(message=message, model=model, llm_provider="minimax_native", response=failure_response)
    if status_code == 500:
        raise InternalServerError(message=message, model=model, llm_provider="minimax_native", response=failure_response)
    raise ServiceUnavailableError(message=message, model=model, llm_provider="minimax_native", response=failure_response)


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

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: "ModelResponse",
        logging_obj: LiteLLMLoggingObj,
        request_data: dict,
        messages: list[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> "ModelResponse":
        if raw_response.status_code == 200:
            try:
                body = raw_response.json()
            except Exception:
                body = None
            if isinstance(body, Mapping):
                failure = _minimax_error_from_body(body)
                if failure is not None:
                    status_code, message = failure
                    _raise_minimax_error(status_code, message, model, raw_response)
        return super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )

    def get_error_class(self, error_message: str, status_code: int, headers: dict | httpx.Headers) -> BaseLLMException:
        if status_code == 401:
            return AuthenticationError(message=error_message, model=None, llm_provider="minimax_native")
        if status_code == 402:
            return PaymentRequiredError(message=error_message, model=None, llm_provider="minimax_native")
        if status_code == 408:
            return Timeout(message=error_message, model=None, llm_provider="minimax_native")
        if status_code == 429:
            return RateLimitError(message=error_message, model=None, llm_provider="minimax_native")
        if status_code == 400:
            return BadRequestError(message=error_message, model=None, llm_provider="minimax_native")
        return OpenAIError(
            status_code=status_code,
            message=error_message,
            headers=headers,
        )
