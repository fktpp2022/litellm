from typing import Final

import pytest

from litellm.llms.minimax.passthrough.transformation import MinimaxPassthroughConfig


@pytest.mark.parametrize(
    ("api_base", "endpoint", "expected"),
    [
        pytest.param(None, "v1/text/chatcompletion_v2", "https://api.minimax.io/v1/text/chatcompletion_v2", id="intl-default"),
        pytest.param("https://api.minimaxi.com", "v1/text/chatcompletion_v2", "https://api.minimaxi.com/v1/text/chatcompletion_v2", id="china-base"),
        pytest.param("https://api.minimaxi.com/v1", "v1/text/chatcompletion_v2", "https://api.minimaxi.com/v1/text/chatcompletion_v2", id="base-with-v1-dedup"),
        pytest.param("https://api.minimaxi.com/anthropic", "v1/text/chatcompletion_v2", "https://api.minimaxi.com/v1/text/chatcompletion_v2", id="anthropic-suffix-stripped"),
        pytest.param("https://api.minimaxi.com/anthropic/v1/messages", "v1/text/chatcompletion_v2", "https://api.minimaxi.com/v1/text/chatcompletion_v2", id="anthropic-messages-suffix-stripped"),
        pytest.param("https://api.minimaxi.com/v1", "v1/files/upload", "https://api.minimaxi.com/v1/files/upload", id="non-chat-native-endpoint"),
        pytest.param("https://api.minimaxi.com", "v1/image/generation/h3/generations", "https://api.minimaxi.com/v1/image/generation/h3/generations", id="image-endpoint"),
    ],
)
def test_passthrough_builds_native_url_without_duplicated_version_segment(
    api_base: str | None, endpoint: str, expected: str
) -> None:
    config: Final = MinimaxPassthroughConfig()
    url, _ = config.get_complete_url(
        api_base=api_base,
        api_key="k",
        model="",
        endpoint=endpoint,
        request_query_params=None,
        litellm_params={},
    )
    assert str(url) == expected
    assert "/v1/v1/" not in str(url)
    assert "/anthropic/v1/text/" not in str(url)


def test_passthrough_injects_bearer_key_and_drops_it_when_absent() -> None:
    config: Final = MinimaxPassthroughConfig()
    assert config.validate_environment(
        headers={}, model="", messages=[], optional_params={}, litellm_params={}, api_key="sk-up", api_base=None
    ) == {"Authorization": "Bearer sk-up"}
    assert config.validate_environment(
        headers={"X-Keep": "1"}, model="", messages=[], optional_params={}, litellm_params={}, api_key=None, api_base=None
    ) == {"X-Keep": "1"}


def test_passthrough_detects_streaming_request_from_body_flag() -> None:
    config: Final = MinimaxPassthroughConfig()
    assert config.is_streaming_request("v1/text/chatcompletion_v2", {"stream": True})
    assert not config.is_streaming_request("v1/text/chatcompletion_v2", {"stream": False})
    assert not config.is_streaming_request("v1/text/chatcompletion_v2", {})


def test_minimax_passthrough_is_registered_in_provider_dispatch() -> None:
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    assert ProviderConfigManager.get_provider_passthrough_config(provider=LlmProviders.MINIMAX, model="") is not None
