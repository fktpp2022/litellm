from litellm.llms.minimax.native.transformation import MinimaxNativeChatConfig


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
