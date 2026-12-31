"""Checks against the real API. They cost a few cents, so they are opt-in:

XAI_LIVE_TESTS=1 XAI_API_KEY=... pytest tests/test_live.py
"""

import os

import grpc
import pytest
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import (
    ChatMessage,
    DocumentBlock,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
)
from llama_index.core.prompts import PromptTemplate
from pydantic import BaseModel
from xai_sdk.tools import image_generation, mcp, web_search, x_search

from llama_index_llms_grok import Grok, GrokFast

pytestmark = pytest.mark.skipif(
    not os.getenv("XAI_LIVE_TESTS"), reason="set XAI_LIVE_TESTS=1 to run"
)


@pytest.fixture
def llm():
    return Grok(reasoning_effort="low")


def test_complete_and_cost(llm):
    response = llm.complete("What is 6 times 7? Answer with the number only.")
    assert "42" in response.text
    assert response.additional_kwargs["cost_usd"] > 0


def test_reasoning_off():
    response = GrokFast().complete("Say hello.")
    assert response.text
    assert response.additional_kwargs["reasoning_tokens"] == 0


@pytest.mark.asyncio
async def test_async_stream(llm):
    chunks = [c async for c in await llm.astream_complete("Count from 1 to 5.")]
    assert "".join(c.delta for c in chunks) == chunks[-1].text
    assert "5" in chunks[-1].text


@pytest.mark.asyncio
async def test_agent_carries_encrypted_reasoning(llm):
    seen = []

    def secret_number(name: str) -> int:
        """Return the secret number of a person."""
        seen.append(name)
        return 7319

    agent = FunctionAgent(tools=[secret_number], llm=llm)
    assert "7319" in str(await agent.run("What is Alice's secret number?"))
    assert seen


def test_encrypted_reasoning_is_accepted_back(llm):
    question = ChatMessage(role="user", content="Is 2027 a prime number?")
    answer = llm.chat([question]).message
    thinking = answer.blocks[0]
    assert isinstance(thinking, ThinkingBlock)
    encrypted = thinking.additional_information["encrypted_content"]
    follow_up = ChatMessage(role="user", content="Are you sure?")
    assert llm.chat([question, answer, follow_up]).message.content

    # xAI does read it: a damaged one is rejected.
    damaged = encrypted[:-40] + "A" * 40
    thinking.additional_information["encrypted_content"] = damaged
    with pytest.raises(grpc.RpcError, match="decrypt"):
        llm.chat([question, answer, follow_up])


def test_multi_agent():
    llm = Grok(model="grok-4.20-multi-agent", agent_count=4)
    assert llm.complete("Say hello.").text


def test_structured_output(llm):
    class Person(BaseModel):
        name: str
        age: int

    prompt = PromptTemplate("Extract the person: {text}")
    person = llm.structured_predict(Person, prompt, text="Alice is 30 years old")
    assert person == Person(name="Alice", age=30)


def test_image(llm):
    url = "https://science.nasa.gov/wp-content/uploads/2023/09/web-first-images-release.png"
    blocks = [TextBlock(text="Describe this image."), ImageBlock(url=url)]
    assert llm.chat([ChatMessage(role="user", blocks=blocks)]).message.content


def test_x_search():
    llm = Grok(reasoning_effort="low", built_in_tools=[x_search()])
    response = llm.complete("Find one recent post by @xai on X and summarize it.")
    assert response.text
    assert response.additional_kwargs["server_side_tool_usage"]


def test_document(llm, tmp_path):
    path = tmp_path / "units.csv"
    path.write_text("city,units\nLima,17\nQuito,4242\n")
    blocks = [TextBlock(text="How many units in Quito?"), DocumentBlock(path=path)]
    answer = llm.chat([ChatMessage(role="user", blocks=blocks)]).message.content
    assert "4242" in answer.replace(",", "")


def test_generated_image_can_be_edited():
    llm = Grok(reasoning_effort="low", built_in_tools=[image_generation()])
    history = [ChatMessage(role="user", content="Draw a plain red circle on white.")]
    for request in ("Make the circle blue.", None):
        response = llm.chat(history)
        assert any(isinstance(b, ImageBlock) for b in response.message.blocks)
        history += [response.message, ChatMessage(role="user", content=request or "")]


def test_inline_citations():
    llm = Grok(
        reasoning_effort="low",
        built_in_tools=[web_search()],
        include=["inline_citations"],
    )
    response = llm.complete("What is the latest Python release? Cite with [[n]] links.")
    assert response.additional_kwargs["citations"]
    # Grok decides whether to cite. If it does, the positions have to match.
    for citation in response.additional_kwargs.get("inline_citations", []):
        cited = response.text[citation["start_index"] : citation["end_index"]]
        assert citation["url"] in cited


def test_remote_mcp():
    server = mcp(server_url="https://mcp.deepwiki.com/mcp", server_label="deepwiki")
    llm = Grok(reasoning_effort="low", built_in_tools=[server])
    response = llm.complete("Use deepwiki: what is run-llama/llama_index?")
    assert response.additional_kwargs["server_side_tool_usage"]


def test_compact(llm):
    history = [ChatMessage(role="user", content="My dog is called Bruno.")]
    history.append(llm.chat(history).message)
    question = ChatMessage(role="user", content="What is my dog called?")
    answer = llm.chat([llm.compact(history), question])
    assert "Bruno" in answer.message.content


def test_stored_conversation():
    llm = Grok(reasoning_effort="low", store_messages=True)
    first = llm.chat([ChatMessage(role="user", content="My code is 8841.")])
    question = ChatMessage(role="user", content="What is my code?")
    second = llm.chat([question], previous_response_id=first.raw["id"])
    assert "8841" in second.message.content
