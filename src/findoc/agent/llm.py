"""Multi-provider LLM factory and prompt-hash-keyed replay adapter (Rule 9 ready)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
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
        strict_hash: bool = False,
        provider_name: str = "replay",
        model_name: str = "offline-replay",
    ) -> None:
        self._responses = list(responses or [])
        self._cursor = 0
        self._by_prompt_hash = dict(by_prompt_hash or {})
        self.strict_hash = strict_hash
        self.prompt_hash_hits = 0
        self.prompt_hash_misses = 0
        self.provider_name = provider_name
        self.model_name = model_name
        self._bound_tools: list[str] = []

    @classmethod
    def from_replay_jsonl(
        cls,
        path: Path,
        *,
        strict_hash: bool = True,
    ) -> ScriptedReplayChatModel:
        """Load prompt-hash-keyed AIMessage responses from an `offline_replay.jsonl` file."""
        by_hash: dict[str, AIMessage] = {}
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                for rec in row.get("llm_records", []):
                    p_hash = rec.get("prompt_hash")
                    if not p_hash:
                        continue
                    usage = rec.get("token_usage") or {}
                    tool_calls = [
                        {
                            "id": tc.get("id") or "replay_call",
                            "name": tc["name"],
                            "args": tc.get("args") or {},
                        }
                        for tc in (rec.get("tool_calls") or [])
                    ]
                    by_hash[p_hash] = AIMessage(
                        content=rec.get("content", ""),
                        tool_calls=tool_calls,
                        usage_metadata={
                            "input_tokens": int(usage.get("input_tokens", 0) or 0),
                            "output_tokens": int(usage.get("output_tokens", 0) or 0),
                            "total_tokens": int(usage.get("total_tokens", 0) or 0),
                        },
                    )
        return cls(
            by_prompt_hash=by_hash,
            strict_hash=strict_hash,
            provider_name="replay",
            model_name=f"offline-replay({path.name})",
        )

    def bind_tools(self, tools: Sequence[Any], **_: Any) -> ScriptedReplayChatModel:
        clone = ScriptedReplayChatModel(
            responses=self._responses[self._cursor :],
            by_prompt_hash=self._by_prompt_hash,
            strict_hash=self.strict_hash,
            provider_name=self.provider_name,
            model_name=self.model_name,
        )
        clone._bound_tools = [getattr(t, "name", str(t)) for t in tools]
        clone._parent = self
        return clone

    def invoke(self, messages: Sequence[BaseMessage], **_: Any) -> AIMessage:
        parent = getattr(self, "_parent", self)
        p_hash = compute_prompt_hash(messages, self._bound_tools)
        if p_hash in parent._by_prompt_hash:
            parent.prompt_hash_hits += 1
            return parent._by_prompt_hash[p_hash]
        parent.prompt_hash_misses += 1
        if parent.strict_hash:
            raise RuntimeError(
                f"Strict replay cache miss for prompt_hash={p_hash} "
                f"(hits={parent.prompt_hash_hits}, misses={parent.prompt_hash_misses})."
            )
        if parent._cursor < len(parent._responses):
            msg = parent._responses[parent._cursor]
            parent._cursor += 1
            return msg
        raise RuntimeError(
            f"Replay exhausted for prompt_hash={p_hash[:12]} (cursor={parent._cursor})."
        )
