"""xAI Grok LLM integration for LlamaIndex using the official xai-sdk."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, AsyncGenerator, Generator, Optional, Sequence, Dict, Type, Union

from llama_index.core.llms import (
    ChatMessage,
    ChatResponse,
    CompletionResponse,
    LLMMetadata,
)
from llama_index.core.llms.callbacks import llm_chat_callback
from llama_index.core.llms.llm import LLM
from llama_index.core.bridge.pydantic import BaseModel, Field, PrivateAttr
from llama_index.core.prompts import PromptTemplate
from llama_index.core.types import Model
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

    def _get_response_token_counts(self, response: Any) -> Dict[str, Any]:
        """Extract token usage from xAI SDK response."""
        token_counts = {}
        
        # Try to extract token usage from response
        # xAI SDK response has usage information
        if hasattr(response, "usage"):
            usage = response.usage
            if hasattr(usage, "prompt_tokens"):
                token_counts["prompt_tokens"] = usage.prompt_tokens
            if hasattr(usage, "completion_tokens"):
                token_counts["completion_tokens"] = usage.completion_tokens
            if hasattr(usage, "total_tokens"):
                token_counts["total_tokens"] = usage.total_tokens
            
            # Calculate total if not provided
            if "total_tokens" not in token_counts and "prompt_tokens" in token_counts and "completion_tokens" in token_counts:
                token_counts["total_tokens"] = token_counts["prompt_tokens"] + token_counts["completion_tokens"]
        
        return token_counts
    
    def _response_to_dict(self, response) -> Dict[str, Any]:
        """Convert xai SDK Response to a serializable dict for LlamaIndex compatibility.
        
        LlamaIndex expects raw to be a dict, not a custom object that might not be iterable.
        """
        try:
            # Convert the Response object to a dict that LlamaIndex can handle
            response_dict = {
                "id": getattr(response, 'id', None),
                "content": getattr(response, 'content', None),
                "role": getattr(response, 'role', None),
                "finish_reason": getattr(response, 'finish_reason', None),
            }
            
            # Add usage info if available
            if hasattr(response, 'usage') and response.usage:
                response_dict["usage"] = {
                    "prompt_tokens": getattr(response.usage, 'prompt_tokens', None),
                    "completion_tokens": getattr(response.usage, 'completion_tokens', None),
                    "total_tokens": getattr(response.usage, 'total_tokens', None),
                }
            
            return response_dict
        except Exception:
            # If conversion fails, return empty dict instead of raw object
            return {}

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

        # Build additional_kwargs with token counts and reasoning
        additional_kwargs = self._get_response_token_counts(response)
        if reasoning_content:
            additional_kwargs["reasoning_content"] = reasoning_content

        chat_message = ChatMessage(
            role="assistant",
            content=content,
            additional_kwargs=additional_kwargs if additional_kwargs else {},
        )

        return ChatResponse(
            message=chat_message,
            raw=self._response_to_dict(response),  # Convert to dict for LlamaIndex compatibility
            additional_kwargs=additional_kwargs,  # Add token counts at response level
        )

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        # complete() uses chat with single user message (standard LlamaIndex pattern)
        response = self.chat([ChatMessage(role="user", content=prompt)], **kwargs)
        return CompletionResponse(
            text=response.message.content or "",
            raw=response.raw,
            additional_kwargs=response.additional_kwargs,  # Include token counts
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
                raw=response.raw if hasattr(response, 'raw') else {},  # Use raw if available, otherwise empty dict
                additional_kwargs=getattr(response, "additional_kwargs", {}),  # Include token counts if available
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

    # Structured Output Support
    def _generate_json_schema_prompt(self, output_cls: Type[Model]) -> str:
        """Generate a prompt with JSON schema from Pydantic model."""
        schema = output_cls.model_json_schema()
        schema_str = json.dumps(schema, indent=2)
        
        prompt = f"""You must respond with valid JSON that matches this exact schema:

{schema_str}

IMPORTANT:
- Return ONLY the JSON object, no other text
- Do not include markdown formatting or code blocks
- Ensure all required fields are present
- Follow the exact structure defined in the schema
"""
        return prompt

    def structured_predict(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> Model:
        """
        Structured prediction - returns a Pydantic model instance.
        
        This method enables structured outputs for LLMTextCompletionProgram and as_structured_llm().
        
        Args:
            output_cls: Pydantic BaseModel class to structure the output
            prompt: Prompt template to use
            llm_kwargs: Additional arguments for the LLM call
            **prompt_args: Arguments to format the prompt with
            
        Returns:
            Instance of output_cls with the structured data
            
        Example:
            ```python
            from pydantic import BaseModel
            from llama_index.core.prompts import PromptTemplate
            from llama_index_llms_grok import Grok
            
            class Person(BaseModel):
                name: str
                age: int
            
            llm = Grok()
            prompt = PromptTemplate("Extract person info: {text}")
            person = llm.structured_predict(Person, prompt, text="John is 30")
            ```
        """
        # Format the user prompt
        formatted_prompt = prompt.format(**prompt_args)
        
        # Add schema instructions
        schema_prompt = self._generate_json_schema_prompt(output_cls)
        full_prompt = f"{formatted_prompt}\n\n{schema_prompt}"
        
        # Get response
        llm_kwargs = llm_kwargs or {}
        response = self.complete(full_prompt, **llm_kwargs)
        
        # Parse and validate JSON response
        try:
            # Clean the response text (remove markdown if present)
            text = response.text.strip()
            if text.startswith("```json"):
                text = text.split("```json")[1].split("```")[0].strip()
            elif text.startswith("```"):
                text = text.split("```")[1].split("```")[0].strip()
            
            # Parse JSON
            data = json.loads(text)
            
            # Validate and return Pydantic model
            return output_cls(**data)
        except (json.JSONDecodeError, ValueError) as e:
            raise ValueError(
                f"Failed to parse structured output. Response was: {response.text[:500]}..."
            ) from e

    async def astructured_predict(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> Model:
        """
        Async structured prediction - returns a Pydantic model instance.
        
        See structured_predict() for details.
        """
        # Use run_in_executor for async
        return await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: self.structured_predict(output_cls, prompt, llm_kwargs, **prompt_args)
        )

    def stream_structured_predict(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> Generator[Model, None, None]:
        """
        Stream structured predictions as they're generated.
        
        Note: For JSON outputs, this yields partial models as more data arrives.
        The final yield will be the complete, validated model.
        """
        # Format the user prompt
        formatted_prompt = prompt.format(**prompt_args)
        
        # Add schema instructions
        schema_prompt = self._generate_json_schema_prompt(output_cls)
        full_prompt = f"{formatted_prompt}\n\n{schema_prompt}"
        
        # Get streaming response
        llm_kwargs = llm_kwargs or {}
        accumulated_text = ""
        
        for chunk in self.stream_complete(full_prompt, **llm_kwargs):
            accumulated_text += chunk.delta or ""
            
            # Try to parse accumulated text
            try:
                text = accumulated_text.strip()
                if text.startswith("```json"):
                    text = text.split("```json")[1].split("```")[0].strip()
                elif text.startswith("```"):
                    text = text.split("```")[1].split("```")[0].strip()
                
                if text:
                    data = json.loads(text)
                    yield output_cls(**data)
            except (json.JSONDecodeError, ValueError):
                # Not yet valid JSON, continue accumulating
                continue

    async def astream_structured_predict(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> AsyncGenerator[Model, None]:
        """
        Async stream structured predictions.
        
        See stream_structured_predict() for details.
        """
        for partial_output in self.stream_structured_predict(
            output_cls, prompt, llm_kwargs, **prompt_args
        ):
            yield partial_output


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