"""xAI Grok LLM integration for LlamaIndex, built on the official xai-sdk."""

from __future__ import annotations

import asyncio
import os
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Dict,
    Generator,
    List,
    Literal,
    Optional,
    Sequence,
    Type,
    Union,
)

import llama_index.core.instrumentation as instrument
from llama_index.core.base.llms.generic_utils import (
    achat_to_completion_decorator,
    astream_chat_to_completion_decorator,
    chat_to_completion_decorator,
    stream_chat_to_completion_decorator,
)
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
    ToolCallBlock,
)
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.program.streaming_utils import (
    process_streaming_content_incremental,
)
from llama_index.core.prompts import PromptTemplate
from llama_index.core.types import Model, PydanticProgramMode
from xai_sdk import AsyncClient, Client

from .utils import (
    StreamAccumulator,
    parse_tool_arguments,
    to_chat_response,
    to_compacted_message,
    to_xai_messages,
    to_xai_response_format,
    to_xai_tool,
    to_xai_tool_choice,
)

if TYPE_CHECKING:
    from llama_index.core.tools.types import BaseTool

dispatcher = instrument.get_dispatcher(__name__)

DEFAULT_MODEL = "grok-4.7"
DEFAULT_CONTEXT_WINDOW = 131_072

# https://docs.x.ai/developers/models (checked 2026-12-31). Matched by prefix, so
# dated and "-latest" names resolve too.
CONTEXT_WINDOWS = {
    "grok-4.7": 500_000,
    "grok-4.6": 500_000,
    "grok-4.5": 500_000,
    "grok-4.3": 1_000_000,
    "grok-4.20": 1_000_000,
}

# https://docs.x.ai/developers/migration/may-15-retirement and the release notes.
# On 2026-12-31 the API served grok-3, grok-4 and the 4 and 4.1 Fast names with
# grok-4.3, and rejected the rest.
RETIRED_MODEL_PREFIXES = (
    "grok-2",
    "grok-3",
    "grok-4-",
    "grok-build-0.1",
    "grok-code-fast",
)

ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh"]


class Grok(FunctionCallingLLM):
    """
    xAI Grok LLM.

    Any keyword argument that is not a field below is sent to the xai-sdk
    ``chat.create`` call on every request (``top_p``, ``seed``, ``service_tier``...).

    Examples:
        ```python
        from llama_index_llms_grok import Grok

        llm = Grok(model="grok-4.7", reasoning_effort="low")  # reads XAI_API_KEY
        print(llm.complete("What is the capital of France?"))
        ```

    """

    model: str = Field(default=DEFAULT_MODEL, description="The Grok model to use.")
    api_key: Optional[str] = Field(
        default=None,
        description="xAI API key. Defaults to the XAI_API_KEY environment variable.",
        exclude=True,
        repr=False,
    )
    api_host: Optional[str] = Field(
        default=None,
        description="API host, e.g. a regional endpoint. Defaults to the SDK's.",
    )
    timeout: Optional[float] = Field(
        default=None,
        description="Request timeout in seconds. Defaults to the SDK's (27 minutes).",
    )
    temperature: Optional[float] = Field(
        default=None, description="Sampling temperature.", ge=0.0, le=2.0
    )
    max_tokens: Optional[int] = Field(
        default=None, description="Maximum number of tokens to generate.", gt=0
    )
    reasoning_effort: Optional[ReasoningEffort] = Field(
        default=None,
        description="How hard the model thinks. Accepted values depend on the model.",
    )
    use_encrypted_content: bool = Field(
        default=True,
        description=(
            "Ask for Grok's encrypted reasoning, so that it can be sent back on the "
            "next turn. Without it, the model loses its reasoning between tool calls."
        ),
    )
    built_in_tools: Optional[List[Any]] = Field(
        default=None,
        description="Tools that run on xAI's servers, from `xai_sdk.tools`.",
        exclude=True,
    )
    context_window: Optional[int] = Field(
        default=None, description="Override the context window known for the model."
    )
    additional_kwargs: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extra arguments for the xai-sdk `chat.create` call.",
    )

    _client: Optional[Client] = PrivateAttr(default=None)
    _async_clients: Dict[asyncio.AbstractEventLoop, AsyncClient] = PrivateAttr(
        default_factory=dict
    )

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if kwargs.pop("show_reasoning", None) is not None:
            warnings.warn(
                "`show_reasoning` has no effect: reasoning is always returned as a "
                "ThinkingBlock, apart from the text.",
                DeprecationWarning,
                stacklevel=2,
            )
        if model == "grok-4" or model.startswith(RETIRED_MODEL_PREFIXES):
            warnings.warn(
                f"xAI has retired '{model}'. Requests may fail, or be served and "
                f"billed as another model. Use '{DEFAULT_MODEL}' or 'grok-4.3': "
                "https://docs.x.ai/developers/models",
                UserWarning,
                stacklevel=2,
            )
        api_key = api_key or os.getenv("XAI_API_KEY")
        if not api_key:
            raise ValueError("Pass `api_key` or set the XAI_API_KEY variable.")

        fields = type(self).model_fields
        extra = {k: kwargs.pop(k) for k in list(kwargs) if k not in fields}
        kwargs["additional_kwargs"] = {**extra, **kwargs.get("additional_kwargs", {})}
        super().__init__(model=model, api_key=api_key, **kwargs)

    @classmethod
    def class_name(cls) -> str:
        return "Grok"

    @property
    def metadata(self) -> LLMMetadata:
        """LLM metadata."""
        known = (w for m, w in CONTEXT_WINDOWS.items() if self.model.startswith(m))
        return LLMMetadata(
            context_window=self.context_window or next(known, DEFAULT_CONTEXT_WINDOW),
            num_output=self.max_tokens or -1,
            model_name=self.model,
            is_chat_model=True,
            # The multi-agent variant takes xAI's built-in tools only.
            is_function_calling_model="multi-agent" not in self.model,
        )

    # --- Requests ------------------------------------------------------------

    def _client_kwargs(self) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {"api_key": self.api_key, "timeout": self.timeout}
        if self.api_host:
            kwargs["api_host"] = self.api_host
        return kwargs

    def _get_client(self) -> Client:
        if self._client is None:
            self._client = Client(**self._client_kwargs())
        return self._client

    def _get_async_client(self) -> AsyncClient:
        # An async gRPC channel belongs to the event loop it was created in.
        loop = asyncio.get_running_loop()
        if loop not in self._async_clients:
            for old in [item for item in self._async_clients if item.is_closed()]:
                del self._async_clients[old]
            self._async_clients[loop] = AsyncClient(**self._client_kwargs())
        return self._async_clients[loop]

    def _request(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> Dict[str, Any]:
        """Build the arguments for the xai-sdk ``chat.create`` call."""
        request = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "reasoning_effort": self.reasoning_effort,
            "use_encrypted_content": self.use_encrypted_content,
            **self.additional_kwargs,
            **kwargs,
        }
        request["messages"] = to_xai_messages(messages)
        request["tools"] = [
            to_xai_tool(spec)
            for spec in [*(self.built_in_tools or []), *(request.get("tools") or [])]
        ] or None
        if request.get("tool_choice") is not None:
            request["tool_choice"] = to_xai_tool_choice(request["tool_choice"])
        request["response_format"] = to_xai_response_format(
            request.get("response_format")
        )
        return {key: value for key, value in request.items() if value is not None}

    # --- Chat ----------------------------------------------------------------

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return self._chat(messages, **kwargs)

    def _chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        chat = self._get_client().chat.create(**self._request(messages, **kwargs))
        return to_chat_response(chat.sample())

    @llm_chat_callback()
    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        return await self._achat(messages, **kwargs)

    async def _achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        client = self._get_async_client()
        chat = client.chat.create(**self._request(messages, **kwargs))
        return to_chat_response(await chat.sample())

    @llm_chat_callback()
    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        return self._stream_chat(messages, **kwargs)

    def _stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        chat = self._get_client().chat.create(**self._request(messages, **kwargs))

        def gen() -> ChatResponseGen:
            accumulator = StreamAccumulator()
            for response, chunk in chat.stream():
                yield accumulator.add(response, chunk)

        return gen()

    @llm_chat_callback()
    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        return await self._astream_chat(messages, **kwargs)

    async def _astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        client = self._get_async_client()
        chat = client.chat.create(**self._request(messages, **kwargs))

        async def gen() -> ChatResponseAsyncGen:
            accumulator = StreamAccumulator()
            async for response, chunk in chat.stream():
                yield accumulator.add(response, chunk)

        return gen()

    # --- Compaction ----------------------------------------------------------

    def compact(self, messages: Sequence[ChatMessage]) -> ChatMessage:
        """
        Shrink a conversation into one message that only Grok can read.

        Send the result as the first message of the next request, in place of
        ``messages``, and the new turns after it.
        """
        proto = to_xai_messages(messages)
        return to_compacted_message(
            self._get_client().chat.compact_context(model=self.model, messages=proto)
        )

    async def acompact(self, messages: Sequence[ChatMessage]) -> ChatMessage:
        """Async version of ``compact``."""
        proto = to_xai_messages(messages)
        client = self._get_async_client()
        return to_compacted_message(
            await client.chat.compact_context(model=self.model, messages=proto)
        )

    # --- Completion ----------------------------------------------------------

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return chat_to_completion_decorator(self._chat)(prompt, **kwargs)

    @llm_completion_callback()
    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        return await achat_to_completion_decorator(self._achat)(prompt, **kwargs)

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        return stream_chat_to_completion_decorator(self._stream_chat)(prompt, **kwargs)

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        stream = astream_chat_to_completion_decorator(self._astream_chat)
        return await stream(prompt, **kwargs)

    # --- Tools ---------------------------------------------------------------

    def _prepare_chat_with_tools(
        self,
        tools: Sequence["BaseTool"],
        user_msg: Optional[Union[str, ChatMessage]] = None,
        chat_history: Optional[List[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        tool_required: bool = False,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        messages = list(chat_history or [])
        if isinstance(user_msg, str):
            user_msg = ChatMessage(role=MessageRole.USER, content=user_msg)
        if user_msg:
            messages.append(user_msg)

        prepared: Dict[str, Any] = {"messages": messages, **kwargs}
        if tools:
            prepared["tools"] = [
                tool.metadata.to_openai_tool(skip_length_check=True) for tool in tools
            ]
            prepared["tool_choice"] = tool_choice or (
                "required" if tool_required else "auto"
            )
            prepared["parallel_tool_calls"] = allow_parallel_tool_calls
        return prepared

    def get_tool_calls_from_response(
        self,
        response: ChatResponse,
        error_on_no_tool_call: bool = True,
        **kwargs: Any,
    ) -> List[ToolSelection]:
        """Return the tool calls that the caller has to execute."""
        calls = [b for b in response.message.blocks if isinstance(b, ToolCallBlock)]
        if not calls and error_on_no_tool_call:
            raise ValueError("Expected at least one tool call, but got none.")
        return [
            ToolSelection(
                tool_id=call.tool_call_id or "",
                tool_name=call.tool_name,
                tool_kwargs=parse_tool_arguments(call.tool_kwargs),
            )
            for call in calls
        ]

    # --- Structured outputs --------------------------------------------------
    #
    # By default the JSON schema goes in `response_format` and xAI enforces it. With
    # any other `pydantic_program_mode`, LlamaIndex's own programs are used.

    def _structured_request(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]],
        prompt_args: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            **(llm_kwargs or {}),
            "messages": self._extend_messages(prompt.format_messages(**prompt_args)),
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": output_cls.__name__,
                    "schema": output_cls.model_json_schema(),
                },
            },
        }

    @dispatcher.span
    def structured_predict(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> Model:
        """Return an instance of ``output_cls``."""
        if self.pydantic_program_mode != PydanticProgramMode.DEFAULT:
            return super().structured_predict(
                output_cls, prompt, llm_kwargs=llm_kwargs, **prompt_args
            )
        request = self._structured_request(output_cls, prompt, llm_kwargs, prompt_args)
        response = self.chat(**request)
        return output_cls.model_validate_json(response.message.content or "")

    @dispatcher.span
    async def astructured_predict(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> Model:
        """Return an instance of ``output_cls``."""
        if self.pydantic_program_mode != PydanticProgramMode.DEFAULT:
            return await super().astructured_predict(
                output_cls, prompt, llm_kwargs=llm_kwargs, **prompt_args
            )
        request = self._structured_request(output_cls, prompt, llm_kwargs, prompt_args)
        response = await self.achat(**request)
        return output_cls.model_validate_json(response.message.content or "")

    def _structured_stream_call(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> Generator[Any, None, None]:
        if self.pydantic_program_mode != PydanticProgramMode.DEFAULT:
            yield from super()._structured_stream_call(
                output_cls, prompt, llm_kwargs, **prompt_args
            )
            return
        request = self._structured_request(output_cls, prompt, llm_kwargs, prompt_args)
        current = None
        for response in self.stream_chat(**request):
            current = process_streaming_content_incremental(
                response, output_cls, current
            )
            yield current

    async def _structured_astream_call(
        self,
        output_cls: Type[Model],
        prompt: PromptTemplate,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        **prompt_args: Any,
    ) -> AsyncGenerator[Any, None]:
        if self.pydantic_program_mode != PydanticProgramMode.DEFAULT:
            return await super()._structured_astream_call(
                output_cls, prompt, llm_kwargs, **prompt_args
            )
        request = self._structured_request(output_cls, prompt, llm_kwargs, prompt_args)

        async def gen() -> AsyncGenerator[Any, None]:
            current = None
            async for response in await self.astream_chat(**request):
                current = process_streaming_content_incremental(
                    response, output_cls, current
                )
                yield current

        return gen()


class GrokReasoning(Grok):
    """Grok 4.7 at high reasoning effort, with a one hour timeout."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("reasoning_effort", "high")
        kwargs.setdefault("timeout", 3600)
        super().__init__(**kwargs)


class GrokFast(Grok):
    """Grok 4.3 with reasoning turned off, the only current model that allows it."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("model", "grok-4.3")
        kwargs.setdefault("reasoning_effort", "none")
        super().__init__(**kwargs)


class _RetiredModelClass(Grok):
    """Base for the classes named after models that xAI has retired."""

    def __init__(self, **kwargs: Any) -> None:
        warnings.warn(
            f"{type(self).__name__} is deprecated because xAI retired its model. It "
            f"now uses '{DEFAULT_MODEL}'; use Grok(model=...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(**kwargs)


class GrokCode(_RetiredModelClass):
    """Deprecated: use ``Grok()``."""


class GrokVision(_RetiredModelClass):
    """Deprecated: use ``Grok()``, which takes images."""


class Grok3(_RetiredModelClass):
    """Deprecated: use ``Grok()``."""


class Grok3Mini(_RetiredModelClass):
    """Deprecated: use ``Grok()``."""
