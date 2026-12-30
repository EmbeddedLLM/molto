"""The vLLM server address that tests pass as `base_url`."""

from molto.providers import LLMEndpoint, LLMProvider

VLLM_ORIGIN = "https://vllm.example"


def base_url_for(provider: LLMProvider | None, endpoint: LLMEndpoint) -> str | None:
    """Return the destination that a vLLM call must name, or `None` to use a provider default.

    The OpenAI SDK appends `/responses` or `/chat/completions` to a base that ends in `/v1`,
    whereas the Anthropic SDK appends `/v1/messages`.
    """
    if provider != "vllm":
        return None
    return VLLM_ORIGIN if endpoint == "messages" else f"{VLLM_ORIGIN}/v1"
