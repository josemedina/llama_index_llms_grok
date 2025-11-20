"""xAI Grok LLM integration for LlamaIndex using the official xai-sdk."""

from __future__ import annotations

import asyncio
import os
from typing import Any, AsyncGenerator, Generator, Optional, Sequence, Dict

from llama_index.core.llms import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
)
from llama_index.core.llms.callbacks import llm_chat_callback
from llama_index.core.llms.llm import LLM
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from xai_sdk import Client
from xai_sdk.chat import user, system, assistant  # helpers for message objects

class Grok(LLM):
    """xAI Grok LLM."""
    
    model: str = Field(
        default="grok-4-1-fast-reasoning",
        description="The Grok model to use (e.g., 'grok-4-1-fast-reasoning', 'grok-4-1-fast-non-reasoning', 'grok-4-fast-reasoning')"
    )
    api_key: Optional[str] = Field(
        default=None,
        description="xAI API key. If not provided, will use XAI_API_KEY environment variable."
    )
    timeout: Optional[int] = Field(
        default=None,
        description="Request timeout in seconds (e.g., 3600 for reasoning models)"
    )
    show_reasoning: bool = Field(
        default=False,
        description="Whether to include reasoning/thinking content in responses"
    )
    
    _client: Client = PrivateAttr()
    _extra_kwargs: Dict[str, Any] = PrivateAttr(default_factory=dict)
    
    def __init__(
        self,
        model: str = "grok-4-1-fast-reasoning",
        api_key: Optional[str] = None,
        timeout: Optional[int] = None,
        show_reasoning: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            timeout=timeout,
            show_reasoning=show_reasoning,
        )
        self._client = Client(
            api_key=self.api_key or os.getenv("XAI_API_KEY"),
            timeout=self.timeout
        )
        self._extra_kwargs = kwargs or {}  # temperature, max_tokens, etc.

    @property
    def metadata(self) -> LLMMetadata:
        """LLM metadata."""
        # Context window varies by model
        context_windows = {
            "grok-4-1-fast-reasoning": 2000000,
            "grok-4-1-fast-non-reasoning": 2000000,
            "grok-4-fast-reasoning": 2000000,
            "grok-4-fast-non-reasoning": 2000000,
            "grok-code-fast-1": 256000,
            "grok-4-0709": 256000,
            "grok-3": 131072,
            "grok-3-mini": 131072,
            "grok-2-1212": 131072,
            "grok-2-vision-1212": 32768,
        }
        context_window = context_windows.get(self.model, 131072)
        
        return LLMMetadata(
            context_window=context_window,
            num_output=32768,  # Safe default, can be overridden
            model_name=self.model,
            is_chat_model=True,
            is_function_calling_model=True,
            is_retrieval_model=False,
        )

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        # Convert LlamaIndex messages → xai-sdk message objects
        xai_messages = []
        for msg in messages:
            role_map = {
                "system": system,
                "user": user,
                "assistant": assistant,
            }
            role_func = role_map.get(msg.role.value, user)
            content = msg.content if isinstance(msg.content, str) else msg.content[0].get("text", "") if msg.content else ""
            xai_messages.append(role_func(content))

        chat = self._client.chat.create(
            model=self.model,
            messages=xai_messages,
            **self._extra_kwargs,
            **kwargs,
        )

        response = chat.sample()  # sync call

        content = response.content or ""
        reasoning_content: Optional[str] = None

        # Grok reasoning models return <thinking>...</thinking> blocks
        if "<thinking>" in content.lower() and not self.show_reasoning:
            parts = content.split("</thinking>", 1)
            if len(parts) > 1:
                reasoning_content = parts[0].split("<thinking>", 1)[1].strip()
                content = parts[1].strip()
            else:
                # malformed, just use full
                reasoning_content = parts[0].strip()

        chat_message = ChatMessage(
            role="assistant",
            content=content,
            additional_kwargs={"reasoning_content": reasoning_content} if reasoning_content else {},
        )

        return ChatResponse(
            message=chat_message,
            raw=response,  # full proto response for debugging / advanced use
        )

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        # complete() uses chat with single user message (standard LlamaIndex pattern)
        response = self.chat([ChatMessage(role="user", content=prompt)], **kwargs)
        return CompletionResponse(
            text=response.message.content or "",
            raw=response.raw,
        )

    # Optional but recommended: streaming (very easy with xai-sdk)
    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> Generator[ChatResponse, None, None]:
        # Convert LlamaIndex messages → xai-sdk message objects
        xai_messages = []
        for msg in messages:
            role_map = {
                "system": system,
                "user": user,
                "assistant": assistant,
            }
            role_func = role_map.get(msg.role.value, user)
            content = msg.content if isinstance(msg.content, str) else msg.content[0].get("text", "") if msg.content else ""
            xai_messages.append(role_func(content))

        chat = self._client.chat.create(model=self.model, messages=xai_messages, **self._extra_kwargs, **kwargs)

        accumulated = ""
        for partial_response, delta in chat.stream():
            delta_text = delta.content or ""
            accumulated += delta_text
            yield ChatResponse(
                message=ChatMessage(role="assistant", content=delta_text),
                delta=delta_text,
            )

        # After stream, optionally strip reasoning from final accumulated if !show_reasoning
        # (or expose both – up to you)

    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> Generator[CompletionResponse, None, None]:
        """Stream completion responses."""
        for response in self.stream_chat([ChatMessage(role="user", content=prompt)], **kwargs):
            yield CompletionResponse(
                text=response.message.content or "",
                delta=response.delta,
                raw=response.raw,
            )

    # Async methods (required by LlamaIndex LLM interface)
    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Async chat - wraps sync method."""
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.chat(messages, **kwargs)
        )

    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        """Async complete - wraps sync method."""
        return await asyncio.get_event_loop().run_in_executor(
            None, lambda: self.complete(prompt, formatted=formatted, **kwargs)
        )

    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> AsyncGenerator[ChatResponse, None]:
        """Async stream chat - wraps sync method."""
        for chunk in self.stream_chat(messages, **kwargs):
            yield chunk

    async def astream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> AsyncGenerator[CompletionResponse, None]:
        """Async stream complete - wraps sync method."""
        for chunk in self.stream_complete(prompt, formatted=formatted, **kwargs):
            yield chunk


# Convenience subclasses
class GrokReasoning(Grok):
    """Grok with reasoning/thinking enabled (uses reasoning tokens)."""
    def __init__(self, **kwargs: Any):
        kwargs.setdefault("model", "grok-4-1-fast-reasoning")
        kwargs.setdefault("timeout", 3600)  # reasoning models can take long
        super().__init__(**kwargs)


class GrokFast(Grok):
    """Grok optimized for speed without reasoning tokens."""
    def __init__(self, **kwargs: Any):
        kwargs.setdefault("model", "grok-4-1-fast-non-reasoning")
        super().__init__(**kwargs)


class GrokCode(Grok):
    """Grok optimized for code generation and analysis."""
    def __init__(self, **kwargs: Any):
        kwargs.setdefault("model", "grok-code-fast-1")
        super().__init__(**kwargs)


class GrokVision(Grok):
    """Grok with vision capabilities for image understanding."""
    def __init__(self, **kwargs: Any):
        kwargs.setdefault("model", "grok-2-vision-1212")
        super().__init__(**kwargs)


class Grok3(Grok):
    """Grok 3 model."""
    def __init__(self, **kwargs: Any):
        kwargs.setdefault("model", "grok-3")
        super().__init__(**kwargs)


class Grok3Mini(Grok):
    """Grok 3 Mini - lightweight version."""
    def __init__(self, **kwargs: Any):
        kwargs.setdefault("model", "grok-3-mini")
        super().__init__(**kwargs)