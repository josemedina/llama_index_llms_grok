"""Conversions between LlamaIndex types and xai-sdk protos."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from llama_index.core.base.llms.types import (
    CachePoint,
    ChatMessage,
    ChatResponse,
    ContentBlock,
    DocumentBlock,
    ImageBlock,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from llama_index.core.llms.utils import parse_partial_json
from xai_sdk.chat import (
    Chunk,
    CompactContextResponse,
    Response,
    chat_pb2,
    file,
    image,
    required_tool,
    text,
    tool,
)
from xai_sdk.service_tier import service_tier_from_proto

ROLES = {
    MessageRole.SYSTEM: chat_pb2.ROLE_SYSTEM,
    MessageRole.DEVELOPER: chat_pb2.ROLE_DEVELOPER,
    MessageRole.USER: chat_pb2.ROLE_USER,
    MessageRole.ASSISTANT: chat_pb2.ROLE_ASSISTANT,
    MessageRole.CHATBOT: chat_pb2.ROLE_ASSISTANT,
    MessageRole.MODEL: chat_pb2.ROLE_ASSISTANT,
    MessageRole.TOOL: chat_pb2.ROLE_TOOL,
    MessageRole.FUNCTION: chat_pb2.ROLE_TOOL,
}

# Calls the caller has to execute. Every other type already ran on xAI's servers.
CLIENT_SIDE_TOOL_TYPES = (
    chat_pb2.TOOL_CALL_TYPE_INVALID,  # the proto default: type not set
    chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
)


# --- LlamaIndex -> xAI -------------------------------------------------------


def parse_tool_arguments(arguments: Union[str, Dict[str, Any], None]) -> Dict[str, Any]:
    """Return tool arguments as a dict, tolerating empty or truncated JSON."""
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = parse_partial_json(arguments or "{}")
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _data_url(block: ImageBlock) -> str:
    data = block.resolve_image(as_base64=True).read().decode()
    return f"data:{block.image_mimetype or 'image/jpeg'};base64,{data}"


def _replay_generated_image(block: ImageBlock, index: int) -> List[chat_pb2.Message]:
    """
    Rebuild the call that generated an image, and its result.

    Grok can only edit an earlier image of its own in this form. As plain content of
    an assistant message it is not usable, and Grok may claim an edit it did not make.
    """
    call = chat_pb2.ToolCall(
        id=f"call-image-{index}",
        type=chat_pb2.TOOL_CALL_TYPE_IMAGE_GENERATION_TOOL,
        status=chat_pb2.TOOL_CALL_STATUS_COMPLETED,
        function=chat_pb2.FunctionCall(
            name="imagine_text_to_image", arguments='{"prompt": ""}'
        ),
    )
    result = {"__type": "image_generation_result", "result": _data_url(block)}
    return [
        chat_pb2.Message(
            role=chat_pb2.ROLE_ASSISTANT, content=[text("")], tool_calls=[call]
        ),
        chat_pb2.Message(
            role=chat_pb2.ROLE_TOOL,
            content=[text(json.dumps(result))],
            tool_calls=[call],
            tool_call_id=call.id,
        ),
    ]


def _document(block: DocumentBlock) -> chat_pb2.Content:
    if block.url:
        return file(url=block.url)
    filename = block.title or ""
    if block.path and filename in ("", "input_document"):  # LlamaIndex's default
        filename = Path(block.path).name
    return file(
        data=block.resolve_document().read(),
        filename=filename,
        mime_type=block.document_mimetype or mimetypes.guess_type(filename)[0],
    )


def _to_xai_message(message: ChatMessage) -> chat_pb2.Message:
    if message.role not in ROLES:
        raise ValueError(f"Unsupported message role: {message.role}")

    proto = chat_pb2.Message(role=ROLES[message.role])
    for block in message.blocks:
        if isinstance(block, TextBlock):
            proto.content.append(text(block.text))
        elif isinstance(block, ImageBlock):
            url = str(block.url) if block.url else _data_url(block)
            proto.content.append(image(url, detail=block.detail or "auto"))
        elif isinstance(block, DocumentBlock):
            proto.content.append(_document(block))
        elif isinstance(block, ThinkingBlock):
            # Only reasoning that Grok itself encrypted can be handed back.
            encrypted = block.additional_information.get("encrypted_content")
            if encrypted:
                proto.encrypted_content = encrypted
                if block.content:
                    proto.reasoning_content = block.content
        elif isinstance(block, ToolCallBlock):
            proto.tool_calls.append(
                chat_pb2.ToolCall(
                    id=block.tool_call_id or "",
                    type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL,
                    function=chat_pb2.FunctionCall(
                        name=block.tool_name,
                        arguments=json.dumps(parse_tool_arguments(block.tool_kwargs)),
                    ),
                )
            )
        elif not isinstance(block, CachePoint):
            raise ValueError(
                f"Unsupported content block for Grok: {type(block).__name__}"
            )

    is_compaction = proto.role == chat_pb2.ROLE_USER and proto.encrypted_content
    if not proto.content and not is_compaction:
        proto.content.append(text(""))
    if proto.role == chat_pb2.ROLE_TOOL:
        proto.tool_call_id = message.additional_kwargs.get("tool_call_id") or ""
    return proto


def to_xai_messages(messages: Sequence[ChatMessage]) -> List[chat_pb2.Message]:
    """Convert a conversation, raising on content Grok cannot take."""
    protos: List[chat_pb2.Message] = []
    for message in messages:
        if ROLES.get(message.role) == chat_pb2.ROLE_ASSISTANT:
            images = [b for b in message.blocks if isinstance(b, ImageBlock)]
            for block in images:
                protos.extend(_replay_generated_image(block, len(protos)))
            if images:
                rest = [b for b in message.blocks if not isinstance(b, ImageBlock)]
                message = message.model_copy(update={"blocks": rest})
        protos.append(_to_xai_message(message))
    return protos


def to_xai_tool(spec: Union[Dict[str, Any], chat_pb2.Tool]) -> chat_pb2.Tool:
    """Accept xai-sdk tools as they are and convert OpenAI-style function specs."""
    if isinstance(spec, chat_pb2.Tool):
        return spec
    function = spec["function"]
    return tool(
        name=function["name"],
        description=function.get("description") or "",
        parameters=function["parameters"],
    )


def to_xai_tool_choice(
    choice: Union[str, Dict[str, Any], chat_pb2.ToolChoice],
) -> Union[str, chat_pb2.ToolChoice]:
    """Accept a mode, a tool name or an OpenAI-style dict."""
    if isinstance(choice, dict):
        choice = str(choice["function"]["name"])
        return required_tool(choice)
    if isinstance(choice, str) and choice not in ("auto", "none", "required"):
        return required_tool(choice)
    return choice


def to_xai_response_format(response_format: Any) -> Any:
    """Convert an OpenAI-style ``json_schema`` dict; pass anything else through."""
    if isinstance(response_format, dict):
        if response_format["type"] != "json_schema":
            return response_format["type"]
        return chat_pb2.ResponseFormat(
            format_type=chat_pb2.FORMAT_TYPE_JSON_SCHEMA,
            schema=json.dumps(response_format["json_schema"]["schema"]),
        )
    return response_format


# --- xAI -> LlamaIndex -------------------------------------------------------


def _client_side_calls(calls: Sequence[chat_pb2.ToolCall]) -> List[ToolCallBlock]:
    return [
        ToolCallBlock(
            tool_call_id=call.id,
            tool_name=call.function.name,
            tool_kwargs=call.function.arguments,
        )
        for call in calls
        if call.type in CLIENT_SIDE_TOOL_TYPES
    ]


def _generated_images(response: Response) -> List[ImageBlock]:
    return [
        ImageBlock(image=output.image, image_mimetype=output.mime_type)
        for output in response.image_outputs
    ]


def _inline_citation(citation: chat_pb2.InlineCitation) -> Dict[str, Any]:
    source = citation.WhichOneof("citation")
    result = {
        "id": citation.id,
        "start_index": citation.start_index,
        "end_index": citation.end_index,
        "source": source.removesuffix("_citation") if source else None,
    }
    if source == "collections_citation":
        result["file_id"] = citation.collections_citation.file_id
    elif source:
        result["url"] = getattr(citation, source).url
    return result


def _build_blocks(
    content: str,
    reasoning: str,
    encrypted: str,
    reasoning_tokens: int,
    images: Sequence[ImageBlock],
    tool_calls: Sequence[ToolCallBlock],
) -> List[ContentBlock]:
    blocks: List[ContentBlock] = []
    if reasoning or encrypted:
        blocks.append(
            ThinkingBlock(
                content=reasoning or None,
                num_tokens=reasoning_tokens or None,
                additional_information=(
                    {"encrypted_content": encrypted} if encrypted else {}
                ),
            )
        )
    if content:
        blocks.append(TextBlock(text=content))
    return [*blocks, *images, *tool_calls]


def _usage(response: Response) -> Dict[str, Any]:
    usage = response.usage
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "cached_prompt_tokens": usage.cached_prompt_text_tokens,
    }


def _raw(response: Response, model: str, service_tier: int) -> Dict[str, Any]:
    # A plain dict: LlamaIndex's TokenCountingHandler reads raw["usage"].
    return {
        "id": response.id,
        "model": model,
        "finish_reason": response.finish_reason,
        "service_tier": service_tier_from_proto(service_tier),
        "usage": _usage(response),
    }


def _additional_kwargs(
    response: Response,
    citations: Iterable[str],
    inline_citations: Iterable[chat_pb2.InlineCitation],
    server_side_tool_usage: Dict[str, int],
) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    if response.usage.total_tokens:
        extra.update(_usage(response))
    if response.cost_usd is not None:
        extra["cost_usd"] = response.cost_usd
    if citations:
        extra["citations"] = list(citations)
    if inline_citations:
        extra["inline_citations"] = [_inline_citation(c) for c in inline_citations]
    if server_side_tool_usage:
        extra["server_side_tool_usage"] = server_side_tool_usage
    return extra


def to_chat_response(response: Response) -> ChatResponse:
    """Convert a complete xAI response."""
    return ChatResponse(
        message=ChatMessage(
            role=MessageRole.ASSISTANT,
            blocks=_build_blocks(
                response.content,
                response.reasoning_content,
                response.encrypted_content,
                response.usage.reasoning_tokens,
                _generated_images(response),
                _client_side_calls(response.tool_calls),
            ),
        ),
        raw=_raw(response, response.proto.model, response.proto.service_tier),
        additional_kwargs=_additional_kwargs(
            response,
            response.citations,
            response.inline_citations,
            response.server_side_tool_usage,
        ),
    )


def to_compacted_message(response: CompactContextResponse) -> ChatMessage:
    """Wrap a compacted conversation as the first message of the next request."""
    return ChatMessage(
        role=MessageRole.USER,
        blocks=[
            ThinkingBlock(
                additional_information={"encrypted_content": response.encrypted_content}
            )
        ],
        additional_kwargs={
            "dropped_message_count": response.dropped_message_count,
            "total_tokens": response.usage.total_tokens,
        },
    )


class StreamAccumulator:
    """
    Turn xAI stream chunks into cumulative LlamaIndex responses.

    Text and citations are gathered from the chunks: reading them from the SDK's
    response would copy everything received so far on every chunk.
    """

    def __init__(self) -> None:
        self._content = ""
        self._reasoning = ""
        self._encrypted: Dict[int, str] = {}  # by output index
        self._tool_calls: Dict[Optional[str], ToolCallBlock] = {}  # by call id
        self._images: List[ImageBlock] = []
        self._citations: List[str] = []
        self._inline_citations: List[chat_pb2.InlineCitation] = []
        self._service_tier = 0  # not reported on every chunk

    def add(self, response: Response, chunk: Chunk) -> ChatResponse:
        delta = chunk.content
        thinking_delta = chunk.reasoning_content
        self._content += delta
        self._reasoning += thinking_delta
        self._citations.extend(chunk.citations)
        self._service_tier = chunk.proto.service_tier or self._service_tier
        self._inline_citations.extend(chunk.inline_citations)
        for output in chunk.choices:
            encrypted = output.proto.delta.encrypted_content
            if encrypted:
                index = output.proto.index
                self._encrypted[index] = self._encrypted.get(index, "") + encrypted
        for call in _client_side_calls(chunk.tool_calls):
            self._tool_calls[call.tool_call_id] = call
        if chunk.tool_outputs:
            self._images = _generated_images(response)

        extra = _additional_kwargs(
            response,
            self._citations,
            self._inline_citations,
            chunk.server_side_tool_usage,
        )
        if thinking_delta:
            extra["thinking_delta"] = thinking_delta

        return ChatResponse(
            message=ChatMessage(
                role=MessageRole.ASSISTANT,
                blocks=_build_blocks(
                    self._content,
                    self._reasoning,
                    self._encrypted[max(self._encrypted)] if self._encrypted else "",
                    response.usage.reasoning_tokens,
                    self._images,
                    list(self._tool_calls.values()),
                ),
            ),
            delta=delta,
            raw=_raw(response, chunk.proto.model, self._service_tier),
            additional_kwargs=extra,
        )
