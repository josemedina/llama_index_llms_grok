"""Models, configuration, chat, completion, streaming, reasoning and images."""

import asyncio
import threading
import warnings

import pytest
from llama_index.core.base.llms.types import (
    AudioBlock,
    ChatMessage,
    DocumentBlock,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
)
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.llms.function_calling import FunctionCallingLLM
from xai_sdk.chat import chat_pb2, image_pb2

from llama_index_llms_grok import (
    Grok,
    Grok3,
    Grok3Mini,
    GrokCode,
    GrokFast,
    GrokReasoning,
    GrokVision,
)

from .conftest import COST_USD, reply

HELLO = [ChatMessage(role="user", content="Hello")]
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 16


# --- Models and configuration ---


def test_defaults(llm):
    assert isinstance(llm, FunctionCallingLLM)
    assert llm.metadata.model_name == "grok-4.7"
    assert llm.metadata.is_chat_model
    assert llm.metadata.is_function_calling_model


@pytest.mark.parametrize(
    ("model", "window"),
    [
        ("grok-4.7", 500_000),
        ("grok-4.6", 500_000),
        ("grok-4.5-latest", 500_000),
        ("grok-4.3", 1_000_000),
        ("grok-4.20-0309-reasoning", 1_000_000),
        ("some-future-model", 131_072),
    ],
)
def test_context_window(model, window):
    assert Grok(model=model, api_key="k").metadata.context_window == window


def test_context_window_override():
    llm = Grok(model="some-future-model", api_key="k", context_window=2_000_000)
    assert llm.metadata.context_window == 2_000_000


def test_multi_agent_model_takes_no_functions():
    llm = Grok(model="grok-4.20-multi-agent", api_key="k")
    assert not llm.metadata.is_function_calling_model


@pytest.mark.parametrize("model", ["grok-4-1-fast-reasoning", "grok-4", "grok-3-mini"])
def test_retired_model_warns(model):
    with pytest.warns(UserWarning, match="has retired"):
        Grok(model=model, api_key="k")


@pytest.mark.parametrize("model", ["grok-4.7", "grok-4.3", "grok-4.20"])
def test_current_model_does_not_warn(model):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Grok(model=model, api_key="k")


@pytest.mark.parametrize("cls", [GrokCode, GrokVision, Grok3, Grok3Mini])
def test_classes_of_retired_models_still_work(cls):
    with pytest.warns(DeprecationWarning, match=cls.__name__):
        assert cls(api_key="k").model == "grok-4.7"


def test_show_reasoning_is_deprecated():
    with pytest.warns(DeprecationWarning, match="show_reasoning"):
        Grok(api_key="k", show_reasoning=True)


def test_api_key_from_environment(monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "from-env")
    assert Grok().api_key == "from-env"


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="XAI_API_KEY"):
        Grok()


def test_api_key_is_not_leaked(llm):
    # LlamaIndex attaches to_dict() to its instrumentation events.
    assert "test-key" not in repr(llm)
    assert "test-key" not in str(llm.to_dict())


def test_parameters_reach_the_api(xai, make_llm):
    xai.answer(reply("ok"), reply("ok"))
    llm = make_llm(temperature=0.5, max_tokens=50, reasoning_effort="low", seed=7)
    llm.chat(HELLO)
    assert xai.request.model == "grok-4.7"
    assert xai.request.temperature == 0.5
    assert xai.request.max_tokens == 50
    assert xai.request.reasoning_effort == chat_pb2.EFFORT_LOW
    assert xai.request.seed == 7

    llm.chat(HELLO, max_tokens=9)
    assert xai.request.max_tokens == 9


def test_unset_parameters_are_left_to_the_api(xai, llm):
    xai.answer(reply("ok"))
    llm.chat(HELLO)
    for field in ("temperature", "max_tokens", "reasoning_effort", "tool_choice"):
        assert not xai.request.HasField(field)


def test_grok_fast_turns_reasoning_off(xai, make_llm):
    xai.answer(reply("ok"))
    make_llm(GrokFast).complete("Hi")
    assert xai.request.model == "grok-4.3"
    assert xai.request.reasoning_effort == chat_pb2.EFFORT_NONE


def test_grok_reasoning(xai, make_llm):
    xai.answer(reply("ok"))
    llm = make_llm(GrokReasoning)
    llm.complete("Hi")
    assert llm.timeout == 3600
    assert xai.request.reasoning_effort == chat_pb2.EFFORT_HIGH


# --- Chat and completion ---


def test_chat(xai, llm):
    xai.answer(reply("Hi there"))
    response = llm.chat(
        [
            ChatMessage(role="system", content="Be nice"),
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Yes?"),
            ChatMessage(role="user", content="Hello again"),
        ]
    )
    assert response.message.content == "Hi there"
    assert [(m.role, m.content[0].text) for m in xai.request.messages] == [
        (chat_pb2.ROLE_SYSTEM, "Be nice"),
        (chat_pb2.ROLE_USER, "Hello"),
        (chat_pb2.ROLE_ASSISTANT, "Yes?"),
        (chat_pb2.ROLE_USER, "Hello again"),
    ]


def test_complete(xai, llm):
    xai.answer(reply("Paris"))
    response = llm.complete("Capital of France?")
    assert response.text == "Paris"
    assert response.additional_kwargs["total_tokens"] == 23


def test_stream_chat(xai, llm):
    xai.answer(reply("one two three"))
    chunks = list(llm.stream_chat(HELLO))
    assert "".join(c.delta for c in chunks) == "one two three"
    # Each message holds the text so far, as LlamaIndex expects.
    assert [c.message.content for c in chunks][:3] == [
        "one ",
        "one two ",
        "one two thre",
    ]
    assert chunks[-1].message.content == "one two three"
    assert chunks[-1].additional_kwargs["total_tokens"] == 23


def test_stream_complete(xai, llm):
    xai.answer(reply("one two three"))
    chunks = list(llm.stream_complete("Count"))
    assert "".join(c.delta for c in chunks) == chunks[-1].text == "one two three"


@pytest.mark.asyncio
async def test_async(xai, llm):
    xai.answer(*[reply("one two three")] * 4)
    assert (await llm.achat(HELLO)).message.content == "one two three"
    assert (await llm.acomplete("Count")).text == "one two three"
    chat = [c async for c in await llm.astream_chat(HELLO)]
    assert chat[-1].message.content == "one two three"
    completion = [c async for c in await llm.astream_complete("Count")]
    assert completion[-1].text == "one two three"


@pytest.mark.asyncio
async def test_async_requests_overlap(xai, llm):
    xai.answer(reply("ok"), reply("ok"))
    xai.barrier = threading.Barrier(2, timeout=10)  # answers once both are in
    await asyncio.gather(llm.achat(HELLO), llm.achat(HELLO))


def test_async_client_survives_a_new_event_loop(xai, llm):
    xai.answer(reply("a"), reply("b"))
    assert asyncio.run(llm.achat(HELLO)).message.content == "a"
    assert asyncio.run(llm.achat(HELLO)).message.content == "b"
    assert len(llm._async_clients) == 1  # the closed loop's client is dropped


# --- Usage ---


def test_usage_and_cost(xai, llm):
    xai.answer(reply("ok"))
    usage = llm.chat(HELLO).additional_kwargs
    assert usage["prompt_tokens"] == 11
    assert usage["completion_tokens"] == 7
    assert usage["reasoning_tokens"] == 5
    assert usage["cached_prompt_tokens"] == 3
    assert usage["cost_usd"] == pytest.approx(COST_USD)


def test_token_counting_handler(xai, make_llm):
    xai.answer(reply("ok"), reply("ok"))
    counter = TokenCountingHandler(tokenizer=str.split)
    llm = make_llm(callback_manager=CallbackManager([counter]))
    llm.chat(HELLO)
    list(llm.stream_chat(HELLO))
    assert counter.prompt_llm_token_count == 22
    assert counter.completion_llm_token_count == 14


# --- Reasoning ---


def _thinking(response):
    return next(b for b in response.message.blocks if isinstance(b, ThinkingBlock))


def test_reasoning_is_separate_from_the_text(xai, llm):
    xai.answer(reply("42", reasoning_content="6 by 7"))
    response = llm.chat(HELLO)
    assert response.message.content == "42"
    assert _thinking(response).content == "6 by 7"
    assert _thinking(response).num_tokens == 5


def test_streamed_reasoning(xai, llm):
    xai.answer(reply("42", reasoning_content="6 by 7", encrypted_content="ENC"))
    chunks = list(llm.stream_chat(HELLO))
    thinking = [c.additional_kwargs.get("thinking_delta", "") for c in chunks]
    assert "".join(thinking) == "6 by 7"
    assert _thinking(chunks[-1]).content == "6 by 7"
    assert _thinking(chunks[-1]).additional_information == {"encrypted_content": "ENC"}


def test_encrypted_reasoning_goes_back_on_the_next_turn(xai, llm):
    xai.answer(reply("42", encrypted_content="ENC"), reply("ok"))
    first = llm.chat(HELLO).message
    assert xai.request.use_encrypted_content
    llm.chat([*HELLO, first, *HELLO])
    assert [m.encrypted_content for m in xai.request.messages] == ["", "ENC", ""]


def test_encrypted_reasoning_can_be_turned_off(xai, make_llm):
    xai.answer(reply("42"))
    make_llm(use_encrypted_content=False).chat(HELLO)
    assert not xai.request.use_encrypted_content


def test_reasoning_from_other_models_is_not_sent(xai, llm):
    xai.answer(reply("ok"))
    foreign = ChatMessage(
        role="assistant", blocks=[ThinkingBlock(content="hmm"), TextBlock(text="42")]
    )
    llm.chat([*HELLO, foreign, *HELLO])
    assert xai.request.messages[1].reasoning_content == ""


# --- Images ---


def test_images(xai, llm):
    xai.answer(reply("A cat"))
    blocks = [
        TextBlock(text="What is this?"),
        ImageBlock(url="https://example.com/cat.png", detail="high"),
        ImageBlock(image=PNG),
    ]
    llm.chat([ChatMessage(role="user", blocks=blocks)])
    question, linked, inline = xai.request.messages[0].content
    assert question.text == "What is this?"
    assert linked.image_url.image_url == "https://example.com/cat.png"
    assert linked.image_url.detail == image_pb2.DETAIL_HIGH
    assert inline.image_url.image_url.startswith("data:image/png;base64,iVBOR")


# --- Documents ---


def _sent_files(xai):
    return [c.file for c in xai.request.messages[0].content if c.HasField("file")]


def test_document_by_url(xai, llm):
    xai.answer(reply("ok"))
    url = "https://example.com/report.pdf"
    llm.chat([ChatMessage(role="user", blocks=[DocumentBlock(url=url)])])
    (sent,) = _sent_files(xai)
    assert sent.url == url
    assert not sent.data


def test_document_by_path(xai, llm, tmp_path):
    xai.answer(reply("ok"))
    path = tmp_path / "sales.csv"
    path.write_text("city,units")
    llm.chat([ChatMessage(role="user", blocks=[DocumentBlock(path=path)])])
    (sent,) = _sent_files(xai)
    assert (sent.data, sent.filename) == (b"city,units", "sales.csv")
    assert sent.mime_type == "text/csv"


def test_document_by_content(xai, llm):
    xai.answer(reply("ok"))
    pdf = b"%PDF-1.4 content"
    blocks = [TextBlock(text="Sum up"), DocumentBlock(data=pdf, title="memo.pdf")]
    llm.chat([ChatMessage(role="user", blocks=blocks)])
    (sent,) = _sent_files(xai)
    assert (sent.data, sent.filename) == (pdf, "memo.pdf")
    assert sent.mime_type == "application/pdf"


# --- Compaction ---


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_compact(xai, llm, is_async):
    history = [ChatMessage(role="system", content="Be brief"), *HELLO]
    compacted = await llm.acompact(history) if is_async else llm.compact(history)
    assert xai.request.model == "grok-4.7"
    assert [m.content[0].text for m in xai.request.input] == ["Be brief", "Hello"]
    assert compacted.additional_kwargs["dropped_message_count"] == 2

    # It survives being stored, and goes first, exactly as xAI returned it.
    compacted = ChatMessage.model_validate_json(compacted.model_dump_json())
    xai.answer(reply("ok"))
    llm.chat([compacted, *HELLO])
    first, second = xai.request.messages
    assert first == chat_pb2.Message(
        role=chat_pb2.ROLE_USER, encrypted_content="COMPACTED"
    )
    assert second.content[0].text == "Hello"


# --- Options that go straight to the SDK ---


def test_sdk_options(xai, make_llm):
    xai.answer(reply("ok"), reply("ok"))
    guideline = {"type": "policy", "category": "violence", "behavior": "decline"}
    llm = make_llm(service_tier="priority", guidelines=[guideline], store_messages=True)
    response = llm.chat(HELLO)
    assert response.raw["service_tier"] == "priority"
    assert len(xai.request.guidelines) == 1
    assert xai.request.store_messages

    *_, last = llm.stream_chat(HELLO, previous_response_id=response.raw["id"])
    assert last.raw["service_tier"] == "priority"
    assert xai.request.previous_response_id == "resp_1"


def test_unsupported_content_is_an_error(llm):
    audio = ChatMessage(role="user", blocks=[AudioBlock(audio=b"abc", format="mp3")])
    with pytest.raises(ValueError, match="AudioBlock"):
        llm.chat([audio])
