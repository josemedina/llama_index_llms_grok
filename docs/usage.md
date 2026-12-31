# Usage guide

- [Setup](#setup)
- [Chat, streaming and async](#chat-streaming-and-async)
- [Models](#models)
- [Parameters](#parameters)
- [Reasoning](#reasoning)
- [Agents and function calling](#agents-and-function-calling)
- [Server-side tools](#server-side-tools)
- [Citations](#citations)
- [Structured outputs](#structured-outputs)
- [Images](#images)
- [Generating images](#generating-images)
- [Documents](#documents)
- [Long conversations](#long-conversations)
- [Conversations stored by xAI](#conversations-stored-by-xai)
- [Priority and moderation](#priority-and-moderation)
- [Tokens and cost](#tokens-and-cost)
- [Problems](#problems)

## Setup

```bash
pip install llama-index-llms-grok
export XAI_API_KEY=...   # from https://console.x.ai
```

You can also pass the key: `Grok(api_key="...")`. To use Grok everywhere in LlamaIndex, set
it as the default. Embeddings are separate: xAI is not used for them.

```python
from llama_index.core import Settings
from llama_index_llms_grok import Grok

Settings.llm = Grok()
```

## Chat, streaming and async

```python
from llama_index.core.llms import ChatMessage
from llama_index_llms_grok import Grok

llm = Grok()
messages = [
    ChatMessage(role="system", content="Answer in one sentence."),
    ChatMessage(role="user", content="Why is the sky blue?"),
]
print(llm.chat(messages).message.content)

for chunk in llm.stream_chat(messages):
    print(chunk.delta, end="", flush=True)
```

`complete` and `stream_complete` take a string. The async versions are `achat`, `acomplete`,
`astream_chat` and `astream_complete`:

```python
import asyncio

from llama_index_llms_grok import Grok


async def main() -> None:
    async for chunk in await Grok().astream_complete("Tell me a short story."):
        print(chunk.delta, end="", flush=True)


asyncio.run(main())
```

## Models

From [xAI's model list](https://docs.x.ai/developers/models), December 2026:

| Model | Context | `reasoning_effort` |
| --- | --- | --- |
| `grok-4.7` (default), `grok-4.6` | 500k | `low`, `medium`, `high` (default), `xhigh` |
| `grok-4.5` | 500k | `low`, `medium`, `high` (default) |
| `grok-4.3` | 1M | `none`, `low` (default), `medium` |
| `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning` | 1M | |
| `grok-4.20-multi-agent` | 1M | not accepted; pass `agent_count=4` or `16` |

`grok-4.20-multi-agent` takes server-side tools but not your own functions.

Any other model name works too; pass `context_window` if it is not in the table. Models
that xAI has retired (Grok 2, 3, 4, 4 Fast, 4.1 Fast, Code Fast) give a warning: some are
rejected, and others are served and billed as `grok-4.3`.

There are two shortcuts: `GrokFast` is `grok-4.3` with reasoning off, and `GrokReasoning` is
`grok-4.7` at high effort with a one hour timeout.

## Parameters

| Parameter | Default | |
| --- | --- | --- |
| `model` | `grok-4.7` | |
| `api_key` | `XAI_API_KEY` | |
| `temperature`, `max_tokens` | set by xAI | |
| `reasoning_effort` | set by xAI | see [Models](#models) |
| `built_in_tools` | none | see [Server-side tools](#server-side-tools) |
| `use_encrypted_content` | `True` | see [Reasoning](#reasoning) |
| `context_window` | by model | what LlamaIndex takes as the limit |
| `timeout` | 27 minutes | in seconds |
| `api_host` | set by the SDK | for example `us.api.grok.com`, the US endpoint |

Any other argument goes to the SDK's `chat.create`, for example `top_p`, `seed` or
`safety_identifier`. All of them can also be given for a single call:

```python
from llama_index_llms_grok import Grok

llm = Grok(temperature=0.2, seed=7)
print(llm.complete("Name a color.", max_tokens=2000))
```

`max_tokens` may cut the answer short, so leave room for it.

## Reasoning

```python
from llama_index.core.base.llms.types import ChatMessage, ThinkingBlock
from llama_index_llms_grok import Grok

llm = Grok(reasoning_effort="high")
response = llm.chat([ChatMessage(role="user", content="Is 2027 a prime number?")])

for block in response.message.blocks:
    if isinstance(block, ThinkingBlock) and block.content:
        print("Reasoning:", block.content)
print("Answer:", response.message.content)
```

xAI returns a summary of the reasoning, and often none when the model thinks little. When
streaming, new reasoning text is in `chunk.additional_kwargs["thinking_delta"]`.

The full reasoning comes encrypted, in the same block. It is sent back on the next turn if
you keep the message as it came, which agents and chat engines do. xAI
[recommends it](https://docs.x.ai/developers/advanced-api-usage/troubleshooting-reasoning):
without it the model loses its reasoning between steps. It only works with API keys of the same
xAI team. Turn it off with `use_encrypted_content=False`.

## Agents and function calling

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index_llms_grok import Grok


def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


async def main() -> None:
    agent = FunctionAgent(tools=[multiply], llm=Grok())
    print(await agent.run("What is 1234 * 4567?"))


asyncio.run(main())
```

Without an agent, ask for the calls and run them yourself:

```python
from llama_index.core.tools import FunctionTool
from llama_index_llms_grok import Grok


def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


llm = Grok()
tool = FunctionTool.from_defaults(multiply)
response = llm.chat_with_tools([tool], user_msg="What is 1234 * 4567?")
for call in llm.get_tool_calls_from_response(response, error_on_no_tool_call=False):
    print(call.tool_name, call.tool_kwargs)
```

`tool_required=True` forces a call, and `tool_choice="multiply"` forces that one.

## Server-side tools

They come from `xai_sdk.tools` and run on xAI's servers: you get the final answer, not the
calls. They can be mixed with your own functions. xAI
[charges for them](https://docs.x.ai/developers/pricing#tools-pricing) apart from tokens.

| Tool | |
| --- | --- |
| `x_search()` | Posts, users and threads on X |
| `web_search()` | Web pages |
| `code_execution()` | Python in a sandbox |
| `collections_search([...])` | Documents uploaded to xAI collections |
| `mcp(server_url=...)` | The tools of a remote MCP server |
| `image_generation()` | See [Generating images](#generating-images) |

```python
from datetime import datetime, timedelta

from llama_index_llms_grok import Grok
from xai_sdk.tools import web_search, x_search

last_week = datetime.now() - timedelta(days=7)
llm = Grok(built_in_tools=[x_search(from_date=last_week), web_search()])
response = llm.complete("What are people saying about LlamaIndex this week?")
print(response.text)
print(response.additional_kwargs["server_side_tool_usage"])
```

xAI's servers connect to a remote MCP server on their own, so it has to be public. Pass
`authorization` if it needs a token, and `allowed_tool_names` to limit what Grok can use.

```python
from llama_index_llms_grok import Grok
from xai_sdk.tools import mcp

deepwiki = mcp(server_url="https://mcp.deepwiki.com/mcp", server_label="deepwiki")
llm = Grok(built_in_tools=[deepwiki])
print(llm.complete("What is the run-llama/llama_index repository about?"))
```

## Citations

Searches return every source they looked at. To know which one supports each statement, ask
for inline citations: links such as `[[1]](https://...)` appear in the text, and their
positions in `inline_citations`. Grok decides when to cite, so the list may be missing.

```python
from llama_index_llms_grok import Grok
from xai_sdk.tools import web_search

llm = Grok(built_in_tools=[web_search()], include=["inline_citations"])
response = llm.complete("What is the latest Python release?")
print("All sources:", response.additional_kwargs.get("citations", []))

for citation in response.additional_kwargs.get("inline_citations", []):
    before = response.text[: citation["start_index"]]
    print(before[-60:], "->", citation["url"])
```

Each one has `id`, `start_index`, `end_index` and `source`, which is `web`, `x` or
`collections`. The first two have a `url`, and the last one a `file_id`.

## Structured outputs

The JSON schema goes with the request and xAI enforces it; nothing is added to your prompt.

```python
from llama_index.core.prompts import PromptTemplate
from llama_index_llms_grok import Grok
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


llm = Grok()
prompt = PromptTemplate("Extract the person: {text}")
person = llm.structured_predict(Person, prompt, text="Alice is 30 years old")
print(person.name, person.age)

for partial in llm.stream_structured_predict(Person, prompt, text="Alice, 30"):
    print(partial)  # fields can be None until the last one
```

`astructured_predict`, `astream_structured_predict` and `as_structured_llm` work too. An
answer that does not fit the class raises pydantic's `ValidationError`.

## Images

```python
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from llama_index_llms_grok import Grok

question = TextBlock(text="What is in this picture?")
picture = ImageBlock(path="photo.jpg")  # or url=, or image=<bytes>
message = ChatMessage(role="user", blocks=[question, picture])
print(Grok().chat([message]).message.content)
```

xAI takes JPEG, PNG, WebP and ICO, up to 25 MiB each. `detail="low"` or `"high"` sets the
resolution it works with.

## Generating images

Grok decides when to draw. The images come in the message, after the text. xAI charges for
each one.

```python
from pathlib import Path

from llama_index.core.llms import ChatMessage, ImageBlock
from llama_index_llms_grok import Grok
from xai_sdk.tools import image_generation

llm = Grok(built_in_tools=[image_generation()])
history = [ChatMessage(role="user", content="Draw a lighthouse at noon.")]
response = llm.chat(history)

for number, block in enumerate(response.message.blocks):
    if isinstance(block, ImageBlock):
        Path(f"image{number}.jpg").write_bytes(block.resolve_image().read())

# Keep the message in the history and Grok can edit its own picture.
history += [response.message, ChatMessage(role="user", content="Make it night.")]
response = llm.chat(history)
```

Check that there is an `ImageBlock` in the response: Grok may answer with text only.

## Documents

PDF, text, CSV and other files go in a `DocumentBlock`, from a path, bytes or a public URL.
Files from a path or bytes are sent inside the request.

```python
from llama_index.core.base.llms.types import DocumentBlock
from llama_index.core.llms import ChatMessage, TextBlock
from llama_index_llms_grok import Grok

question = TextBlock(text="What are the three main risks in this report?")
report = DocumentBlock(path="report.pdf")  # or url=, or data=<bytes> with title=
message = ChatMessage(role="user", blocks=[question, report])
print(Grok().chat([message]).message.content)
```

With `data`, pass a `title` that ends in the file extension.

This is for asking about a few files. For many documents, index them with LlamaIndex as
usual and use Grok to answer.

## Long conversations

`compact` turns a conversation into one message that only Grok can read, much shorter than
the original. Use it in place of the old messages:

```python
from llama_index.core.llms import ChatMessage
from llama_index_llms_grok import Grok

llm = Grok()
history = [
    ChatMessage(role="system", content="You are a travel agent."),
    ChatMessage(role="user", content="I am in Oslo with my dog, Bruno."),
]
history.append(llm.chat(history).message)

history = [llm.compact(history)]
history.append(ChatMessage(role="user", content="What is my dog called?"))
print(llm.chat(history).message.content)
```

It must stay first in the list. The conversation has to fit in the model's context window
when you compact it, and compacting costs tokens too, so it pays off in long conversations.
There is an async `acompact`.

## Conversations stored by xAI

By default you send the whole conversation every time and xAI does not store it. If you
prefer that xAI keeps it, for 30 days, send only the new message:

```python
from llama_index.core.llms import ChatMessage
from llama_index_llms_grok import Grok

llm = Grok(store_messages=True)
first = llm.chat([ChatMessage(role="user", content="My code is 8841.")])
follow_up = ChatMessage(role="user", content="What is my code?")
response = llm.chat([follow_up], previous_response_id=first.raw["id"])
```

## Priority and moderation

```python
from llama_index_llms_grok import Grok

llm = Grok(
    service_tier="priority",
    guidelines=[{"type": "policy", "category": "violence", "behavior": "decline"}],
)
response = llm.complete("Tell me about the Trojan War.")
print(response.raw["service_tier"])
```

[Priority](https://docs.x.ai/developers/advanced-api-usage/priority-processing) costs more
per token. `raw["service_tier"]` says whether you got it.
[Guidelines](https://docs.x.ai/developers/advanced-api-usage/custom-moderation-controls)
exist for `violence`, `nsfw` and `profanity`.

## Tokens and cost

```python
from llama_index_llms_grok import Grok

usage = Grok().complete("Hello!").additional_kwargs
print(usage["total_tokens"], usage["reasoning_tokens"], usage["cost_usd"])
```

There are also `prompt_tokens`, `completion_tokens` and `cached_prompt_tokens`.
`total_tokens` includes the reasoning, and `cost_usd` the server-side tools. When streaming,
read them from the last chunk. LlamaIndex's `TokenCountingHandler` works as well, without
counting the reasoning.

## Problems

**`PERMISSION_DENIED`, "used all available credits"**: add credit in the
[xAI console](https://console.x.ai).

**`Could not decrypt the provided encrypted_content`**: a message was changed after Grok
returned it. Keep messages as they came.

**`INVALID_ARGUMENT` that mentions the reasoning effort**: the model does not take that level. See
[Models](#models).

**A warning that the model is retired**: move to `grok-4.7` or `grok-4.3`.

**`Unsupported content block for Grok`**: audio and video are not supported.

Errors from the API are `grpc.RpcError`; `error.details()` has xAI's message.
