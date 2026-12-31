"""Checks against the real API. They cost a few cents, so they are opt-in:

XAI_LIVE_TESTS=1 XAI_API_KEY=... pytest tests/test_live.py
"""

import os

import grpc
import pytest
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.base.llms.types import (
    ChatMessage,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
)
from llama_index.core.prompts import PromptTemplate
from pydantic import BaseModel
from xai_sdk.tools import x_search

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
