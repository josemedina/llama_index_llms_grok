# llama-index-llms-grok

[![PyPI](https://img.shields.io/pypi/v/llama-index-llms-grok)](https://pypi.org/project/llama-index-llms-grok/)
[![CI](https://github.com/josemedina/llama_index_llms_grok/actions/workflows/ci.yml/badge.svg)](https://github.com/josemedina/llama_index_llms_grok/actions/workflows/ci.yml)

Use xAI's Grok models in [LlamaIndex](https://github.com/run-llama/llama_index), through
the official [`xai-sdk`](https://github.com/xai-org/xai-sdk-python). An independent
project, not affiliated with xAI or LlamaIndex.

```bash
pip install llama-index-llms-grok
export XAI_API_KEY=...   # from https://console.x.ai
```

```python
from llama_index_llms_grok import Grok

llm = Grok(model="grok-4.7")
print(llm.complete("What is the capital of France?"))
```

`Grok` is a regular LlamaIndex LLM: `chat`, `complete`, their streaming and async
versions, query engines and agents all work as usual.

## Do you need this package?

Maybe not. Grok also has an OpenAI-compatible API, and LlamaIndex's
[`OpenAILike`](https://developers.llamaindex.ai/python/framework/integrations/llm/grok/)
is enough for chat, streaming, function calling, structured outputs and images. It uses the
Chat Completions endpoint, which xAI
[has deprecated](https://docs.x.ai/developers/model-capabilities/legacy/chat-completions).

This package is for what that route leaves out:

| | `Grok` | `OpenAILike` |
| --- | --- | --- |
| Reasoning kept between tool calls and turns | yes, encrypted | no |
| X search, web search, code execution, remote MCP on xAI's side | yes | no |
| `reasoning_effort` | a parameter | only through `additional_kwargs` |
| Cost of each request | `cost_usd` | in the raw response |
| Context window of each model | known | you set it |

Compared with `llama-index-llms-openai-like` 0.9.0. `OpenAIResponses`, in
`llama-index-llms-openai` 0.9.1, can reach xAI's newer Responses endpoint and its server-side
tools, but it ignores `reasoning_options` for Grok models and does not send the encrypted
reasoning back.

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

Grok reasons before it calls a tool. The encrypted reasoning it returns is kept in the
message and sent back with the tool result, as xAI
[recommends](https://docs.x.ai/developers/advanced-api-usage/troubleshooting-reasoning).
Turn it off with `use_encrypted_content=False`.

## X search and other server-side tools

Tools from `xai_sdk.tools` run on xAI's servers, alone or next to your own functions. xAI
[charges for them](https://docs.x.ai/developers/pricing#tools-pricing) apart from tokens.

```python
from llama_index_llms_grok import Grok
from xai_sdk.tools import web_search, x_search

llm = Grok(built_in_tools=[x_search(), web_search()])
response = llm.complete("What are people saying about LlamaIndex this week?")
print(response.text)
print(response.additional_kwargs["citations"])
```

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
```

`stream_structured_predict`, the async versions and `as_structured_llm` work too.

## Reasoning

```python
from llama_index.core.base.llms.types import ChatMessage, ThinkingBlock
from llama_index_llms_grok import Grok

llm = Grok(reasoning_effort="low")
response = llm.chat([ChatMessage(role="user", content="Is 2027 a prime number?")])

for block in response.message.blocks:
    if isinstance(block, ThinkingBlock) and block.content:
        print("Reasoning:", block.content)
print("Answer:", response.message.content)
```

xAI returns a summary of the reasoning, and often none when the model thinks little. When
streaming, new reasoning text is in `chunk.additional_kwargs["thinking_delta"]`.

## Images

```python
from llama_index.core.llms import ChatMessage, ImageBlock, TextBlock
from llama_index_llms_grok import Grok

question = TextBlock(text="What is in this picture?")
picture = ImageBlock(path="photo.jpg")  # or url=, or image=<bytes>
message = ChatMessage(role="user", blocks=[question, picture])
print(Grok().chat([message]).message.content)
```

## Tokens and cost

```python
from llama_index_llms_grok import Grok

usage = Grok().complete("Hello!").additional_kwargs
print(usage["total_tokens"], usage["reasoning_tokens"], usage["cost_usd"])
```

LlamaIndex's `TokenCountingHandler` works as well.

## Models

From [xAI's model list](https://docs.x.ai/developers/models), December 2026:

| Model | Context | `reasoning_effort` |
| --- | --- | --- |
| `grok-4.7` (default), `grok-4.6` | 500k | `low`, `medium`, `high` (default), `xhigh` |
| `grok-4.5` | 500k | `low`, `medium`, `high` (default) |
| `grok-4.3` | 1M | `none`, `low` (default), `medium` |
| `grok-4.20-0309-reasoning`, `grok-4.20-0309-non-reasoning` | 1M | |
| `grok-4.20-multi-agent` | 1M | not accepted; pass `agent_count=4` or `16`. No function calling |

Any other model name works too; pass `context_window` if it is not in the table. Models
that xAI has retired (Grok 2, 3, 4, 4 Fast, 4.1 Fast, Code Fast) give a warning.

There are two shortcuts: `GrokFast` is `grok-4.3` with reasoning off, and `GrokReasoning` is
`grok-4.7` at high effort with a one hour timeout.

## Parameters

`model`, `api_key`, `temperature`, `max_tokens`, `reasoning_effort`, `timeout`, `api_host`
(for example `us.api.grok.com`), `context_window`, `use_encrypted_content` and `built_in_tools`.
Any other argument is passed to the SDK's
[`chat.create`](https://github.com/xai-org/xai-sdk-python), for example `top_p` or `seed`.

## Development

```bash
uv venv && uv pip install -e . --group dev
uv run --no-project pytest
```

The tests run the real `xai-sdk` against a local gRPC server, without network or API key.
`tests/test_live.py` calls the real API and only runs if you ask for it.

## License

MIT
