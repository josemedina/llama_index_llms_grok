"""Basic usage examples for llama-index-llms-grok."""

import os
from pathlib import Path
from llama_index.core.llms import ChatMessage
from llama_index_llms_grok import (
    Grok,
    GrokFast,
    GrokReasoning,
    GrokCode,
    GrokVision,
    Grok3,
    Grok3Mini,
)

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, will use environment variables directly


def example_basic_chat():
    """Example: Basic chat with Grok."""
    print("=== Basic Chat Example ===")
    llm = Grok()  # Uses XAI_API_KEY from environment
    
    messages = [
        ChatMessage(role="system", content="You are a helpful assistant."),
        ChatMessage(role="user", content="What is the capital of France?"),
    ]
    
    response = llm.chat(messages)
    print(f"Response: {response.message.content}\n")


def example_fast_model():
    """Example: Using the fast non-reasoning model."""
    print("=== Fast Model Example ===")
    llm = GrokFast()
    
    response = llm.complete("Explain quantum computing in one sentence.")
    print(f"Response: {response.text}\n")


def example_reasoning_model():
    """Example: Using the reasoning model."""
    print("=== Reasoning Model Example ===")
    llm = GrokReasoning(show_reasoning=False)
    
    response = llm.complete(
        "If it takes 5 machines 5 minutes to make 5 widgets, "
        "how long would it take 100 machines to make 100 widgets?"
    )
    
    # Check if reasoning was captured
    if hasattr(response, 'raw') and response.raw:
        if hasattr(response.raw, 'additional_kwargs'):
            reasoning = response.raw.additional_kwargs.get('reasoning_content')
            if reasoning:
                print(f"Reasoning: {reasoning}\n")
    
    print(f"Answer: {response.text}\n")


def example_streaming():
    """Example: Streaming responses."""
    print("=== Streaming Example ===")
    llm = GrokFast()
    
    messages = [ChatMessage(role="user", content="Tell me a short joke.")]
    
    print("Response: ", end="", flush=True)
    for chunk in llm.stream_chat(messages):
        print(chunk.delta, end="", flush=True)
    print("\n")


def example_custom_parameters():
    """Example: Using custom parameters."""
    print("=== Custom Parameters Example ===")
    llm = Grok(
        model="grok-4-1-fast-non-reasoning",
        temperature=0.7,
        max_tokens=100,
    )
    
    response = llm.complete("Write a creative tagline for an AI company.")
    print(f"Response: {response.text}\n")


def example_code_model():
    """Example: Using Grok Code for code generation."""
    print("=== Code Generation Example (GrokCode) ===")
    llm = GrokCode()
    
    response = llm.complete(
        "Write a Python function to calculate the nth Fibonacci number using memoization."
    )
    print(f"Response:\n{response.text}\n")


def example_grok3():
    """Example: Using Grok 3 model."""
    print("=== Grok 3 Example ===")
    llm = Grok3()
    
    response = llm.complete("Explain the concept of machine learning in simple terms.")
    print(f"Response: {response.text}\n")


def example_grok3_mini():
    """Example: Using Grok 3 Mini (lightweight)."""
    print("=== Grok 3 Mini Example ===")
    llm = Grok3Mini()
    
    response = llm.complete("What is the speed of light?")
    print(f"Response: {response.text}\n")


def example_vision_info():
    """Example: GrokVision information (vision requires image input)."""
    print("=== Grok Vision Info ===")
    print("GrokVision supports image understanding with the grok-2-vision-1212 model.")
    print("Context window: 32K tokens")
    print("Note: Image input functionality requires additional setup with the xAI SDK.")
    print("Model initialized successfully.\n")
    
    # Just demonstrate initialization
    llm = GrokVision()
    print(f"Model: {llm.model}")
    print(f"Context window: {llm.metadata.context_window:,} tokens\n")


def main():
    """Run all examples."""
    # Check for API key
    if not os.getenv("XAI_API_KEY"):
        print("Error: XAI_API_KEY environment variable not set!")
        print("Get your API key from https://console.x.ai/")
        return
    
    try:
        # Basic examples
        example_basic_chat()
        example_fast_model()
        example_streaming()
        example_custom_parameters()
        
        # New model examples
        print("\n" + "="*50)
        print("Testing New Specialized Models")
        print("="*50 + "\n")
        
        example_code_model()
        example_grok3()
        example_grok3_mini()
        example_vision_info()
        
        # Reasoning model example (may take longer)
        print("\n" + "="*50)
        print("Running reasoning model example (this may take a minute)...")
        print("="*50 + "\n")
        example_reasoning_model()
        
        print("\n" + "="*50)
        print("✅ All examples completed successfully!")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
