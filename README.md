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
versions, query engines and agents all work as usual. The [usage guide](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md)
covers everything it can do.

## An agent that searches X

Your own functions and the tools that run on xAI's servers work together:

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index_llms_grok import Grok
from xai_sdk.tools import x_search

notes = []


def save_note(title: str, summary: str) -> str:
    """Save a note for later."""
    notes.append((title, summary))
    return "Saved"


async def main() -> None:
    llm = Grok(built_in_tools=[x_search()])
    agent = FunctionAgent(tools=[save_note], llm=llm)
    print(await agent.run("What do people say about LlamaIndex on X? Save a note."))


asyncio.run(main())
```

## What it does

Every item links to its section of the guide.

- [Agents and function calling](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#agents-and-function-calling), keeping Grok's
  encrypted reasoning between tool calls
- [Server-side tools](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#server-side-tools): X search, web search, code
  execution, collections and remote MCP servers, with
  [citations](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#citations)
- [Structured outputs](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#structured-outputs) that xAI enforces, also streamed
- [Images](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#images) and [documents](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#documents) as input
- [Image generation and editing](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#generating-images) in the conversation
- [Reasoning](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#reasoning): effort levels and summaries
- [Compaction](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#long-conversations) of long conversations
- [Tokens and cost](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#tokens-and-cost) of each request

Voice, video and the Batch API are out of scope: use the `xai-sdk` for those.

## Do you need this package?

Maybe not. Grok also has an OpenAI-compatible API, and LlamaIndex's
[`OpenAILike`](https://developers.llamaindex.ai/python/framework/integrations/llm/grok/)
is enough for chat, streaming, function calling, structured outputs and image input. It
uses the Chat Completions endpoint, which xAI
[has deprecated](https://docs.x.ai/developers/model-capabilities/legacy/chat-completions).

This package is for what that route leaves out:

| | `Grok` | `OpenAILike` |
| --- | --- | --- |
| Reasoning kept between tool calls and turns | yes, encrypted | no |
| X search, web search, code execution, remote MCP on xAI's side | yes | no |
| Image generation in the conversation | yes | no |
| `reasoning_effort` | a parameter | only through `additional_kwargs` |
| Cost of each request | `cost_usd` | in the raw response |
| Context window of each model | known | you set it |

Compared with `llama-index-llms-openai-like` 0.9.0. `OpenAIResponses`, in
`llama-index-llms-openai` 0.9.1, can reach xAI's newer Responses endpoint and its server-side
tools, but it ignores `reasoning_options` for Grok models and does not send the encrypted
reasoning back.

## Models

The default is `grok-4.7`. See [the list](https://github.com/josemedina/llama_index_llms_grok/blob/main/docs/usage.md#models), with context windows and
reasoning levels. Models that xAI has retired give a warning.

## Development

```bash
uv venv && uv pip install -e . --group dev
uv run --no-project pytest
```

The tests run the real `xai-sdk` against a local gRPC server, without network or API key,
and include the examples of this page and of the guide. `tests/test_live.py` calls the real
API and only runs if you ask for it.

Changes are in the [changelog](https://github.com/josemedina/llama_index_llms_grok/blob/main/CHANGELOG.md).

## License

MIT
