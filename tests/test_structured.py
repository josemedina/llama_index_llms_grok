"""Structured outputs."""

import json

import pytest
from llama_index.core.llms import ChatMessage
from llama_index.core.program import FunctionCallingProgram, LLMTextCompletionProgram
from llama_index.core.prompts import PromptTemplate
from llama_index.core.types import PydanticProgramMode
from pydantic import BaseModel, ValidationError
from xai_sdk.chat import chat_pb2

from .conftest import reply, tool_call


class Person(BaseModel):
    name: str
    age: int


ALICE = Person(name="Alice", age=30)
JSON = ALICE.model_dump_json()
PROMPT = PromptTemplate("Extract the person: {text}")


def assert_schema_sent(xai):
    sent = xai.request.response_format
    assert sent.format_type == chat_pb2.FORMAT_TYPE_JSON_SCHEMA
    assert json.loads(sent.schema) == Person.model_json_schema()


def test_structured_predict(xai, llm):
    xai.answer(reply(JSON))
    assert llm.structured_predict(Person, PROMPT, text="Alice, 30") == ALICE
    assert_schema_sent(xai)
    assert xai.request.messages[0].content[0].text == "Extract the person: Alice, 30"


@pytest.mark.asyncio
async def test_astructured_predict(xai, llm):
    xai.answer(reply(JSON))
    assert await llm.astructured_predict(Person, PROMPT, text="Alice, 30") == ALICE
    assert_schema_sent(xai)


def test_stream_structured_predict(xai, llm):
    xai.answer(reply(JSON))
    partials = list(llm.stream_structured_predict(Person, PROMPT, text="Alice, 30"))
    assert_schema_sent(xai)
    assert any(p.age is None for p in partials)  # usable before it is complete
    assert partials[-1].model_dump() == ALICE.model_dump()


@pytest.mark.asyncio
async def test_astream_structured_predict(xai, llm):
    xai.answer(reply(JSON))
    stream = await llm.astream_structured_predict(Person, PROMPT, text="Alice, 30")
    partials = [p async for p in stream]
    assert_schema_sent(xai)
    assert partials[-1].model_dump() == ALICE.model_dump()


def test_as_structured_llm(xai, llm):
    xai.answer(reply(JSON))
    structured = llm.as_structured_llm(Person)
    response = structured.chat([ChatMessage(role="user", content="Alice, 30")])
    assert response.raw == ALICE
    assert_schema_sent(xai)


def test_invalid_output_is_an_error(xai, llm):
    xai.answer(reply('{"name": "Alice"}'))
    with pytest.raises(ValidationError):
        llm.structured_predict(Person, PROMPT, text="Alice")


def test_function_mode(xai, make_llm):
    xai.answer(reply(tool_calls=[tool_call("Person", JSON)]))
    llm = make_llm(pydantic_program_mode=PydanticProgramMode.FUNCTION)
    assert llm.structured_predict(Person, PROMPT, text="Alice, 30") == ALICE
    assert xai.request.tools[0].function.name == "Person"
    assert not xai.request.HasField("response_format")


@pytest.mark.parametrize("program", [LLMTextCompletionProgram, FunctionCallingProgram])
def test_programs(xai, llm, program):
    calls = [tool_call("Person", JSON)] if program is FunctionCallingProgram else []
    xai.answer(reply("" if calls else JSON, tool_calls=calls))
    extract = program.from_defaults(
        output_cls=Person, llm=llm, prompt_template_str="Extract the person: {text}"
    )
    assert extract(text="Alice, 30") == ALICE
