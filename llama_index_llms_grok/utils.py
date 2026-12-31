"""Conversions between LlamaIndex types and xai-sdk protos."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Union

from llama_index.core.base.llms.types import (
    CachePoint,
    ChatMessage,
    ChatResponse,
    ContentBlock,
    ImageBlock,
    MessageRole,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from llama_index.core.llms.utils import parse_partial_json
from xai_sdk.chat import Chunk, Response, chat_pb2, image, required_tool, text, tool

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


def _image_url(block: ImageBlock) -> str:
    if block.url:
        return str(block.url)
    data = block.resolve_image(as_base64=True).read().decode()
    return f"data:{block.image_mimetype or 'image/jpeg'};base64,{data}"


def to_xai_message(message: ChatMessage) -> chat_pb2.Message:
    """Convert a ChatMessage, raising on content Grok cannot take."""
    if message.role not in ROLES:
        raise ValueError(f"Unsupported message role: {message.role}")

    proto = chat_pb2.Message(role=ROLES[message.role])
    for block in message.blocks:
        if isinstance(block, TextBlock):
            proto.content.append(text(block.text))
        elif isinstance(block, ImageBlock):
            proto.content.append(
                image(_image_url(block), detail=block.detail or "auto")
            )
        elif isinstance(block, ThinkingBlock):
            # Only reasoning that Grok itself encrypted can be handed back.
            encrypted = block.additional_information.get("encrypted_content")
            if encrypted:
                proto.encrypted_content = encrypted
                proto.reasoning_content = block.content or ""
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

    if not proto.content:
        proto.content.append(text(""))
    if proto.role == chat_pb2.ROLE_TOOL:
        proto.tool_call_id = message.additional_kwargs.get("tool_call_id") or ""
    return proto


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


def _build_blocks(
    content: str,
    reasoning: str,
    encrypted: str,
    reasoning_tokens: int,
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
    blocks.extend(tool_calls)
    return blocks


def _usage(response: Response) -> Dict[str, Any]:
    usage = response.usage
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "cached_prompt_tokens": usage.cached_prompt_text_tokens,
    }


def _raw(response: Response) -> Dict[str, Any]:
    # A plain dict: LlamaIndex's TokenCountingHandler reads raw["usage"].
    return {
        "id": response.id,
        "model": response.proto.model,
        "finish_reason": response.finish_reason,
        "usage": _usage(response),
    }


def _additional_kwargs(response: Response) -> Dict[str, Any]:
    extra: Dict[str, Any] = {}
    if response.usage.total_tokens:
        extra.update(_usage(response))
    if response.cost_usd is not None:
        extra["cost_usd"] = response.cost_usd
    if response.citations:
        extra["citations"] = list(response.citations)
    if response.server_side_tool_usage:
        extra["server_side_tool_usage"] = response.server_side_tool_usage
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
                _client_side_calls(response.tool_calls),
            ),
        ),
        raw=_raw(response),
        additional_kwargs=_additional_kwargs(response),
    )


class StreamAccumulator:
    """Turn xAI stream chunks into cumulative LlamaIndex responses."""

    def __init__(self) -> None:
        self._content = ""
        self._reasoning = ""
        self._encrypted: Dict[int, str] = {}  # by output index
        self._tool_calls: Dict[Optional[str], ToolCallBlock] = {}  # by call id

    def add(self, response: Response, chunk: Chunk) -> ChatResponse:
        delta = chunk.content
        thinking_delta = chunk.reasoning_content
        self._content += delta
        self._reasoning += thinking_delta
        for output in chunk.choices:
            encrypted = output.proto.delta.encrypted_content
            if encrypted:
                index = output.proto.index
                self._encrypted[index] = self._encrypted.get(index, "") + encrypted
        for call in _client_side_calls(chunk.tool_calls):
            self._tool_calls[call.tool_call_id] = call

        extra = _additional_kwargs(response)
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
                    list(self._tool_calls.values()),
                ),
            ),
            delta=delta,
            raw=_raw(response),
            additional_kwargs=extra,
        )
