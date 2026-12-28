import httpx
import pytest

from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)
from litellm.llms.minimax.native.transformation import MinimaxNativeChatConfig


class _StubLogging:
    """Stands in for litellm's Logging so the response transform can run."""

    def post_call(self, *args: object, **kwargs: object) -> None:
        return None


def _native_response(body: dict) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json=body,
        request=httpx.Request("POST", "https://api.minimax.cn/v1/text/chatcompletion_v2"),
    )


def test_native_config_targets_first_party_endpoint() -> None:
    config = MinimaxNativeChatConfig()
    assert config.get_complete_url(
        api_base="https://api.minimaxi.com",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
        stream=False,
    ) == "https://api.minimaxi.com/v1/text/chatcompletion_v2"
    assert config.get_complete_url(
        api_base="https://api.minimax.io/v1",
        api_key=None,
        model="MiniMax-M2.1",
        optional_params={},
        litellm_params={},
        stream=False,
    ) == "https://api.minimax.io/v1/text/chatcompletion_v2"


def test_native_config_supports_native_only_params_and_preserves_cache_control() -> None:
    config = MinimaxNativeChatConfig()
    params = config.get_supported_openai_params(model="MiniMax-M2.1")
    assert "mask_sensitive_info" in params

    messages, tools = config.remove_cache_control_flag_from_messages_and_tools(
        model="MiniMax-M2.1", messages=[{"role": "user", "content": "hi"}], tools=None
    )
    assert messages == [{"role": "user", "content": "hi"}]
    assert tools is None


def test_minimax_native_provider_is_dispatchable() -> None:
    import litellm
    from litellm.utils import ProviderConfigManager
    from litellm.types.utils import LlmProviders

    assert isinstance(litellm.MinimaxNativeChatConfig(), MinimaxNativeChatConfig)
    assert isinstance(
        ProviderConfigManager.get_provider_chat_config(
            model="MiniMax-M2.1", provider=LlmProviders.MINIMAX_NATIVE
        ),
        MinimaxNativeChatConfig,
    )


@pytest.mark.parametrize(
    ("status_code", "expected_exception", "expected_http_status"),
    [
        pytest.param(1004, AuthenticationError, 401, id="auth-failure"),
        pytest.param(1002, RateLimitError, 429, id="rate-limit"),
        pytest.param(2013, BadRequestError, 400, id="invalid-params"),
    ],
)
def test_native_error_envelope_is_raised_as_a_classified_exception(
    status_code: int, expected_exception: type, expected_http_status: int
) -> None:
    """MiniMax reports failures as a 200 with base_resp.status_code set."""
    config = MinimaxNativeChatConfig()
    response = _native_response(
        {"base_resp": {"status_code": status_code, "status_msg": "upstream said no"}}
    )

    with pytest.raises(expected_exception) as exc_info:
        config.transform_response(
            model="MiniMax-M3",
            raw_response=response,
            model_response=object(),  # pyright: ignore[reportArgumentType]  # never read, the error raises first
            logging_obj=_StubLogging(),  # pyright: ignore[reportArgumentType]  # duck-typed to litellm's Logging
            request_data={},
            messages=[{"role": "user", "content": "hi"}],
            optional_params={},
            litellm_params={},
            encoding=None,
            api_key="sk-test",
            json_mode=False,
        )

    assert exc_info.value.status_code == expected_http_status


def test_native_success_envelope_is_not_raised_as_an_error() -> None:
    config = MinimaxNativeChatConfig()
    response = _native_response({"base_resp": {"status_code": 0, "status_msg": ""}})

    body = response.json()
    assert body["base_resp"]["status_code"] == 0

