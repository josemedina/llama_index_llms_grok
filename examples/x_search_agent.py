"""An agent that mixes X search, which runs at xAI, with a local function.

Needs XAI_API_KEY. xAI charges for X search apart from tokens.
"""

import asyncio

from llama_index.core.agent.workflow import AgentStream, FunctionAgent
from xai_sdk.tools import x_search

from llama_index_llms_grok import Grok

notes = []


def save_note(title: str, summary: str) -> str:
    """Save a note for later."""
    notes.append((title, summary))
    return "Saved"


async def main() -> None:
    agent = FunctionAgent(
        tools=[save_note],
        llm=Grok(reasoning_effort="low", built_in_tools=[x_search()]),
        system_prompt="Research on X and save one note per finding.",
    )
    handler = agent.run("What are developers saying about LlamaIndex? Two findings.")
    async for event in handler.stream_events():
        if isinstance(event, AgentStream):
            print(event.delta, end="", flush=True)
    await handler

    for title, summary in notes:
        print(f"\n- {title}: {summary}")


if __name__ == "__main__":
    asyncio.run(main())
