"""Example demonstrating token counting with Grok models."""

import os
from pathlib import Path
from llama_index.core.llms import ChatMessage
from llama_index_llms_grok import Grok, GrokFast
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core import Settings

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    env_path = Path(__file__).parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass


def example_token_counting_basic():
    """Example: Basic token counting from response."""
    print("=== Basic Token Counting ===\n")
    
    llm = Grok()
    
    messages = [
        ChatMessage(role="user", content="What is the capital of France? Answer in one word."),
    ]
    
    response = llm.chat(messages)
    
    print(f"Response: {response.message.content}")
    print(f"\nToken Usage:")
    if response.additional_kwargs:
        print(f"  Prompt tokens: {response.additional_kwargs.get('prompt_tokens', 'N/A')}")
        print(f"  Completion tokens: {response.additional_kwargs.get('completion_tokens', 'N/A')}")
        print(f"  Total tokens: {response.additional_kwargs.get('total_tokens', 'N/A')}")
    else:
        print("  Token usage not available in response")
    print()


def example_token_counting_with_handler():
    """Example: Using TokenCountingHandler for automatic tracking."""
    print("=== Token Counting with Handler ===\n")
    
    # Note: TokenCountingHandler may not work perfectly with Grok
    # since it expects specific token counting methods.
    # The token counts from additional_kwargs are more reliable.
    
    try:
        token_counter = TokenCountingHandler()
        callback_manager = CallbackManager([token_counter])
        
        llm = Grok(callback_manager=callback_manager)
        
        messages = [
            ChatMessage(role="user", content="Write a haiku about AI."),
        ]
        
        response = llm.chat(messages)
        
        print(f"Response: {response.message.content}\n")
        
        # Try to get token counts from handler
        print(f"TokenCountingHandler Stats:")
        print(f"  Total embedding tokens: {token_counter.total_embedding_token_count}")
        print(f"  Total LLM prompt tokens: {token_counter.total_llm_token_count}")
        print(f"  Total LLM completion tokens: {token_counter.total_llm_token_count}")
        
        # Also show from response (more reliable for Grok)
        print(f"\nFrom Response additional_kwargs:")
        if response.additional_kwargs:
            print(f"  Prompt tokens: {response.additional_kwargs.get('prompt_tokens', 'N/A')}")
            print(f"  Completion tokens: {response.additional_kwargs.get('completion_tokens', 'N/A')}")
            print(f"  Total tokens: {response.additional_kwargs.get('total_tokens', 'N/A')}")
        print()
        
    except Exception as e:
        print(f"Note: TokenCountingHandler may not work perfectly with Grok: {e}")
        print("Use response.additional_kwargs for reliable token counts.\n")


def example_completion_token_counting():
    """Example: Token counting with complete() method."""
    print("=== Complete() Token Counting ===\n")
    
    llm = GrokFast()
    
    response = llm.complete("Explain quantum computing in exactly 10 words.")
    
    print(f"Response: {response.text}")
    print(f"\nToken Usage:")
    if response.additional_kwargs:
        print(f"  Prompt tokens: {response.additional_kwargs.get('prompt_tokens', 'N/A')}")
        print(f"  Completion tokens: {response.additional_kwargs.get('completion_tokens', 'N/A')}")
        print(f"  Total tokens: {response.additional_kwargs.get('total_tokens', 'N/A')}")
    print()


def example_multi_turn_tracking():
    """Example: Tracking tokens across multiple turns."""
    print("=== Multi-Turn Token Tracking ===\n")
    
    llm = Grok()
    
    conversation = [
        ChatMessage(role="user", content="What is 2+2?"),
    ]
    
    total_prompt_tokens = 0
    total_completion_tokens = 0
    
    # Turn 1
    response1 = llm.chat(conversation)
    print(f"Turn 1: {response1.message.content}")
    if response1.additional_kwargs:
        prompt_tokens = response1.additional_kwargs.get('prompt_tokens', 0)
        completion_tokens = response1.additional_kwargs.get('completion_tokens', 0)
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        print(f"  Tokens: {prompt_tokens} prompt + {completion_tokens} completion")
    
    # Add assistant response to conversation
    conversation.append(response1.message)
    conversation.append(ChatMessage(role="user", content="What is that multiplied by 3?"))
    
    # Turn 2
    response2 = llm.chat(conversation)
    print(f"Turn 2: {response2.message.content}")
    if response2.additional_kwargs:
        prompt_tokens = response2.additional_kwargs.get('prompt_tokens', 0)
        completion_tokens = response2.additional_kwargs.get('completion_tokens', 0)
        total_prompt_tokens += prompt_tokens
        total_completion_tokens += completion_tokens
        print(f"  Tokens: {prompt_tokens} prompt + {completion_tokens} completion")
    
    print(f"\nTotal Conversation:")
    print(f"  Total prompt tokens: {total_prompt_tokens}")
    print(f"  Total completion tokens: {total_completion_tokens}")
    print(f"  Total tokens: {total_prompt_tokens + total_completion_tokens}")
    print()


def main():
    """Run all token counting examples."""
    # Check for API key
    if not os.getenv("XAI_API_KEY"):
        print("Error: XAI_API_KEY environment variable not set!")
        print("Get your API key from https://console.x.ai/")
        return
    
    try:
        example_token_counting_basic()
        example_completion_token_counting()
        example_multi_turn_tracking()
        
        # This one might have issues with TokenCountingHandler
        print("=" * 60)
        print("NOTE: The following example shows TokenCountingHandler,")
        print("which may not work perfectly with Grok models.")
        print("Use response.additional_kwargs for reliable token counts.")
        print("=" * 60)
        print()
        example_token_counting_with_handler()
        
        print("\n" + "="*60)
        print("✅ Token counting examples completed!")
        print("="*60)
        print("\nIMPORTANT: For Grok models, use `response.additional_kwargs`")
        print("to get token counts. The TokenCountingHandler may not work")
        print("correctly since xAI SDK uses a different response format.")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
