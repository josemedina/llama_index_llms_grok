"""Basic tests for llama-index-llms-grok package."""

import os
import pytest
from llama_index.core.llms import ChatMessage
from llama_index_llms_grok import Grok, GrokFast, GrokReasoning


@pytest.fixture
def api_key():
    """Get API key from environment."""
    key = os.getenv("XAI_API_KEY")
    if not key:
        pytest.skip("XAI_API_KEY not set")
    return key


def test_import():
    """Test that we can import the package."""
    from llama_index_llms_grok import Grok, GrokFast, GrokReasoning
    assert Grok is not None
    assert GrokFast is not None
    assert GrokReasoning is not None


def test_grok_init(api_key):
    """Test Grok initialization."""
    llm = Grok(api_key=api_key)
    assert llm.model == "grok-4.1"
    assert llm.metadata.model_name == "grok-4.1"
    assert llm.metadata.is_chat_model is True


def test_grok_fast_init(api_key):
    """Test GrokFast initialization."""
    llm = GrokFast(api_key=api_key)
    assert llm.model == "grok-4.1-fast"


def test_grok_reasoning_init(api_key):
    """Test GrokReasoning initialization."""
    llm = GrokReasoning(api_key=api_key)
    assert llm.model == "grok-4.1"


def test_chat(api_key):
    """Test basic chat functionality."""
    llm = Grok(api_key=api_key, model="grok-4.1-fast")
    messages = [
        ChatMessage(role="user", content="Say 'Hello' and nothing else.")
    ]
    response = llm.chat(messages)
    assert response.message.content is not None
    assert len(response.message.content) > 0


def test_complete(api_key):
    """Test complete functionality."""
    llm = GrokFast(api_key=api_key)
    response = llm.complete("What is 2+2? Answer with just the number.")
    assert response.text is not None
    assert "4" in response.text


def test_stream_chat(api_key):
    """Test streaming chat."""
    llm = GrokFast(api_key=api_key)
    messages = [ChatMessage(role="user", content="Count to 3.")]
    
    chunks = []
    for chunk in llm.stream_chat(messages):
        chunks.append(chunk.delta)
    
    assert len(chunks) > 0
    full_response = "".join(chunks)
    assert len(full_response) > 0


def test_stream_complete(api_key):
    """Test streaming complete."""
    llm = GrokFast(api_key=api_key)
    
    chunks = []
    for chunk in llm.stream_complete("Say 'test'."):
        chunks.append(chunk.delta)
    
    assert len(chunks) > 0


def test_metadata():
    """Test LLM metadata."""
    llm = Grok()
    metadata = llm.metadata
    assert metadata.model_name == "grok-4.1"
    assert metadata.is_chat_model is True
    assert metadata.is_function_calling_model is True
    assert metadata.context_window > 0
    assert metadata.num_output > 0


if __name__ == "__main__":
    # Simple manual test
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("Error: XAI_API_KEY environment variable not set")
        exit(1)
    
    print("Testing Grok initialization...")
    llm = Grok(api_key=api_key, model="grok-4.1-fast")
    
    print("Testing chat...")
    response = llm.chat([ChatMessage(role="user", content="Say hello!")])
    print(f"Response: {response.message.content}")
    
    print("\nAll basic tests passed!")
