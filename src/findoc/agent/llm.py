"""Multi-provider LLM factory and prompt-hash-keyed replay adapter (Rule 9 ready)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from findoc.config import Settings, get_settings


def _serialize_message(msg: BaseMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": msg.type,
        "content": msg.content,
    }
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        payload["tool_calls"] = [
            {
                "name": tc.get("name"),
                "args": tc.get("args"),
                "id": tc.get("id"),
            }
            for tc in tool_calls
        ]
    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id:
        payload["tool_call_id"] = tool_call_id
    return payload


def compute_prompt_hash(
    messages: Sequence[BaseMessage],
    tool_names: Sequence[str] = (),
) -> str:
    """Compute a deterministic SHA-256 hash over prompt messages and bound tool names."""
    canonical = json.dumps(
        {
            "messages": [_serialize_message(m) for m in messages],
            "tools": sorted(tool_names),
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_chat_model(settings: Settings | None = None) -> tuple[BaseChatModel, str, str]:
    """Instantiate the configured LangChain chat model from Settings.

    Returns `(chat_model, provider_name, model_name)`.
    """
    cfg = settings or get_settings()
    provider = cfg.llm_provider

    if provider == "azure_openai":
        if not cfg.azure_openai_api_key or not cfg.azure_openai_endpoint:
            raise ValueError(
                "Azure OpenAI selected (LLM_PROVIDER=azure_openai) but "
                "AZURE_OPENAI_API_KEY or AZURE_OPENAI_ENDPOINT is missing in .env."
            )
        endpoint = cfg.azure_openai_endpoint.rstrip("/")
        if endpoint.endswith("/openai/v1"):
            from langchain_openai import ChatOpenAI

            model = ChatOpenAI(
                base_url=f"{endpoint}/",
                api_key=cfg.azure_openai_api_key,
                model=cfg.azure_openai_deployment,
                temperature=0.0,
                timeout=45.0,
                max_retries=2,
            )
        else:
            from langchain_openai import AzureChatOpenAI

            model = AzureChatOpenAI(
                azure_endpoint=f"{endpoint}/",
                api_key=cfg.azure_openai_api_key,
                azure_deployment=cfg.azure_openai_deployment,
                api_version=cfg.azure_openai_api_version,
                temperature=0.0,
                timeout=45.0,
                max_retries=2,
            )
        return model, "azure_openai", cfg.azure_openai_deployment

    if provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError(
                "Gemini selected (LLM_PROVIDER=gemini) but GEMINI_API_KEY is missing in .env."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=cfg.gemini_model,
            google_api_key=cfg.gemini_api_key,
            temperature=0.0,
            timeout=45.0,
            max_retries=2,
        )
        return model, "gemini", cfg.gemini_model

    if provider == "openai":
        if not cfg.openai_api_key:
            raise ValueError(
                "OpenAI selected (LLM_PROVIDER=openai) but OPENAI_API_KEY is missing in .env."
            )
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            model=cfg.openai_model,
            api_key=cfg.openai_api_key,
            temperature=0.0,
            timeout=45.0,
            max_retries=2,
        )
        return model, "openai", cfg.openai_model

    raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


class ScriptedReplayChatModel:
    """Deterministic LLM replay adapter supporting sequential or prompt-hash-keyed playback.

    Used by deterministic tests and Step 7's zero-cost CI replay runner (Rule 9).
    """

    def __init__(
        self,
        responses: Sequence[AIMessage] | None = None,
        *,
        by_prompt_hash: dict[str, AIMessage] | None = None,
        provider_name: str = "replay",
        model_name: str = "offline-replay",
    ) -> None:
        self._responses = list(responses or [])
        self._cursor = 0
        self._by_prompt_hash = dict(by_prompt_hash or {})
        self.provider_name = provider_name
        self.model_name = model_name
        self._bound_tools: list[str] = []

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> ScriptedReplayChatModel:
        clone = ScriptedReplayChatModel(
            responses=self._responses[self._cursor :],
            by_prompt_hash=self._by_prompt_hash,
            provider_name=self.provider_name,
            model_name=self.model_name,
        )
        clone._bound_tools = [getattr(t, "name", str(t)) for t in tools]
        # Share cursor state if sequential replay is used across bound/unbound invocations
        clone._parent = self
        return clone

    def invoke(self, messages: Sequence[BaseMessage], **_: Any) -> AIMessage:
        parent = getattr(self, "_parent", self)
        p_hash = compute_prompt_hash(messages, self._bound_tools)
        if p_hash in parent._by_prompt_hash:
            return parent._by_prompt_hash[p_hash]
        if parent._cursor < len(parent._responses):
            msg = parent._responses[parent._cursor]
            parent._cursor += 1
            return msg
        raise RuntimeError(
            f"Replay exhausted for prompt_hash={p_hash[:12]} (cursor={parent._cursor})."
        )
