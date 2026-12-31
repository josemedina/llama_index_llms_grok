"""Function calling, agents and xAI's server-side tools."""

import json

import pytest
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import ChatMessage, ToolCallBlock
from llama_index.core.tools import FunctionTool
from xai_sdk.chat import chat_pb2
from xai_sdk.tools import web_search, x_search

from .conftest import reply, tool_call


def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


TOOL = FunctionTool.from_defaults(multiply)
CALL = tool_call("multiply", '{"a": 6, "b": 7}')


def test_chat_with_tools(xai, llm):
    xai.answer(reply(tool_calls=[CALL]))
    response = llm.chat_with_tools([TOOL], user_msg="6 by 7?")
    (selection,) = llm.get_tool_calls_from_response(response)
    assert selection.tool_id == "call_1"
    assert selection.tool_name == "multiply"
    assert selection.tool_kwargs == {"a": 6, "b": 7}

    (sent,) = xai.request.tools
    assert sent.function.name == "multiply"
    assert set(json.loads(sent.function.parameters)["properties"]) == {"a", "b"}
    assert xai.request.tool_choice.mode == chat_pb2.TOOL_MODE_AUTO
    assert xai.request.HasField("parallel_tool_calls")  # xAI's default is true
    assert not xai.request.parallel_tool_calls


def test_streamed_tool_call(xai, llm):
    xai.answer(reply("Let me see", tool_calls=[CALL]))
    *_, last = llm.stream_chat_with_tools([TOOL], user_msg="6 by 7?")
    assert last.message.content == "Let me see"
    (selection,) = llm.get_tool_calls_from_response(last)
    assert selection.tool_kwargs == {"a": 6, "b": 7}


def test_tool_choice(xai, llm):
    xai.answer(*[reply(tool_calls=[CALL])] * 3)
    llm.chat_with_tools([TOOL], "6 by 7?", tool_required=True)
    assert xai.request.tool_choice.mode == chat_pb2.TOOL_MODE_REQUIRED
    llm.chat_with_tools([TOOL], "6 by 7?", tool_choice="multiply")
    assert xai.request.tool_choice.function_name == "multiply"
    choice = {"type": "function", "function": {"name": "multiply"}}
    llm.chat_with_tools([TOOL], "6 by 7?", tool_choice=choice)
    assert xai.request.tool_choice.function_name == "multiply"


def test_chat_history_is_not_modified(xai, llm):
    xai.answer(reply("ok"))
    history = [ChatMessage(role="user", content="Hello")]
    llm.chat_with_tools([TOOL], user_msg="6 by 7?", chat_history=history)
    assert len(history) == 1
    assert len(xai.request.messages) == 2


def test_no_tool_call(xai, llm):
    xai.answer(reply("42"))
    response = llm.chat_with_tools([TOOL], user_msg="6 by 7?")
    assert llm.get_tool_calls_from_response(response, error_on_no_tool_call=False) == []
    with pytest.raises(ValueError, match="at least one tool call"):
        llm.get_tool_calls_from_response(response)


def test_predict_and_call(xai, llm):
    xai.answer(reply(tool_calls=[CALL]))
    assert llm.predict_and_call([TOOL], user_msg="6 by 7?").response == "42"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False])
async def test_function_agent(xai, llm, streaming):
    xai.answer(
        reply(tool_calls=[CALL], reasoning_content="Use it", encrypted_content="ENC"),
        reply("It is 42"),
    )
    agent = FunctionAgent(tools=[TOOL], llm=llm, streaming=streaming)
    assert str(await agent.run("6 by 7?")) == "It is 42"

    # The second request carries the call, its reasoning and its result.
    *_, call, result = xai.request.messages
    assert call.role == chat_pb2.ROLE_ASSISTANT
    assert call.encrypted_content == "ENC"
    assert call.tool_calls[0].id == "call_1"
    assert json.loads(call.tool_calls[0].function.arguments) == {"a": 6, "b": 7}
    assert result.role == chat_pb2.ROLE_TOOL
    assert result.tool_call_id == "call_1"
    assert result.content[0].text == "42"


@pytest.mark.parametrize("arguments", ["", '{"a": 1, "b"', {"a": 1}])
def test_history_with_odd_arguments_is_sent_as_valid_json(xai, llm, arguments):
    xai.answer(reply("ok"))
    call = ToolCallBlock(tool_call_id="1", tool_name="multiply", tool_kwargs=arguments)
    llm.chat([ChatMessage(role="assistant", blocks=[call])])
    json.loads(xai.request.messages[0].tool_calls[0].function.arguments)


# --- Tools that run on xAI's servers ---

SEARCH = tool_call(
    "x_keyword_search", '{"q": "x"}', "srv_1", chat_pb2.TOOL_CALL_TYPE_X_SEARCH_TOOL
)
SEARCHED = [
    reply(tool_calls=[SEARCH], encrypted_content="ENC1"),
    chat_pb2.CompletionMessage(role=chat_pb2.ROLE_TOOL, content="posts"),
    reply("People like it", encrypted_content="ENC2"),
]


def test_built_in_tools(xai, make_llm):
    xai.answer(SEARCHED)
    xai.citations = ["https://x.com/i/status/1"]
    llm = make_llm(built_in_tools=[x_search(), web_search()])
    response = llm.complete("What do people say?")
    assert [t.WhichOneof("tool") for t in xai.request.tools] == [
        "x_search",
        "web_search",
    ]
    assert response.text == "People like it"
    assert response.additional_kwargs["citations"] == ["https://x.com/i/status/1"]


def test_built_in_calls_are_not_handed_to_the_caller(xai, make_llm):
    xai.answer(SEARCHED, SEARCHED)
    llm = make_llm(built_in_tools=[x_search()])
    whole = llm.chat_with_tools([TOOL], user_msg="?")
    *_, streamed = llm.stream_chat_with_tools([TOOL], user_msg="?")
    assert [t.WhichOneof("tool") for t in xai.request.tools] == ["x_search", "function"]
    for response in (whole, streamed):
        assert response.message.content == "People like it"
        assert not llm.get_tool_calls_from_response(
            response, error_on_no_tool_call=False
        )
        thinking = response.message.blocks[0]
        assert thinking.additional_information == {"encrypted_content": "ENC2"}
