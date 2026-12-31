# Changelog

All notable changes to llama-index-llms-grok will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-31

### Added
- Documents: `DocumentBlock` with a path, bytes or a URL.
- Images that Grok generates with `image_generation()` come in the message as
  `ImageBlock`, and Grok can edit them on later turns. Before, they were lost.
- `inline_citations` in `additional_kwargs`, with positions in the text.
- `compact` and `acompact`, to shrink long conversations.
- `raw["service_tier"]`.
- A [usage guide](docs/usage.md).

### Changed
- Long streams no longer copy all the text received so far on every chunk.
- Requires `xai-sdk` 1.21.

## [0.2.0] - 2026-12-31

### Fixed
- `astream_chat` and `astream_complete` could not be awaited, which broke every LlamaIndex
  component that streams asynchronously, agents included.
- Agents and `predict_and_call` failed: the class announced function calling but did not
  implement it. `Grok` is now a `FunctionCallingLLM`.
- Images were dropped without notice, and tool results were sent as user messages.
- Streamed messages held only the last fragment instead of the text so far.
- Async methods ran the sync client in a thread; they now use the SDK's async client.
- The API key no longer appears in `repr()` or in LlamaIndex's instrumentation events.
- The project links on PyPI pointed to a repository that does not exist.

### Added
- `reasoning_effort`, `temperature`, `max_tokens`, `api_host` and `context_window`.
- Encrypted reasoning is kept in the message and sent back on the next turn.
- `built_in_tools`, for the tools that run on xAI's servers, with their citations.
- `cost_usd`, `reasoning_tokens` and `cached_prompt_tokens` in `additional_kwargs`.
- A warning when the model has been retired by xAI.
- Tests that need no network, and CI.

### Changed
- The default model is `grok-4.7`. xAI retired `grok-4-1-fast-reasoning` in May 2026.
- `GrokFast` is now `grok-4.3` with reasoning off, and `GrokReasoning` is `grok-4.7`.
- Structured outputs use xAI's native JSON schema support instead of prompt instructions.
  Invalid output raises pydantic's `ValidationError`, which is a `ValueError`.
- Reasoning comes in a `ThinkingBlock`, not in `additional_kwargs["reasoning_content"]`.
- `raw` no longer repeats the content and role of the message.
- Requires Python 3.11, like current `llama-index-core`, and `xai-sdk` 1.18.

### Deprecated
- `GrokCode`, `GrokVision`, `Grok3` and `Grok3Mini`: their models are gone, so they use
  `grok-4.7`.
- `show_reasoning`, which has no effect.

## [0.1.2] - 2025-11-20

### Fixed
- **CRITICAL FIX**: Fixed `'Response' object is not iterable` error in production usage
  - Root cause: LlamaIndex internals were trying to iterate over the raw xai SDK `Response` object
  - Solution: Convert xai SDK `Response` to a serializable dict before passing to LlamaIndex
  - Added `_response_to_dict()` helper method to safely convert Response objects
  - Now `raw` contains a dict instead of the xai SDK Response object, making it compatible with LlamaIndex internals
- Fixed streaming responses to handle missing `raw` attribute gracefully

### Changed
- Response `raw` attribute now contains a dict with response metadata instead of the xai SDK Response object
- Dict includes: id, content, role, finish_reason, and usage information

## [0.1.1] - 2025-11-20

### Added
- **Full Structured Output Support**: Complete implementation of structured predictions
  - `structured_predict()` method for direct Pydantic model outputs
  - `astructured_predict()` for async structured predictions
  - `stream_structured_predict()` for streaming structured outputs
  - `astream_structured_predict()` for async streaming
- **LLMTextCompletionProgram Compatibility**: Full support for LlamaIndex's structured output programs
- **as_structured_llm() Support**: Create structured LLMs that always return Pydantic models
- **JSON Schema Generation**: Automatic conversion from Pydantic models to JSON schemas
- **Response Parsing**: Automatic markdown stripping and JSON validation
- **Comprehensive Examples**: Added `examples/structured_outputs_example.py` with 7+ working examples

### Fixed
- Fixed `'Response' object is not iterable` error when using `LLMTextCompletionProgram`
- Improved structured output reliability with enhanced prompt engineering
- Better JSON parsing with automatic markdown code block handling

### Documentation
- Added `STRUCTURED_OUTPUTS.md` - Complete 15+ page guide to structured outputs
- Added `STRUCTURED_OUTPUTS_SUMMARY.md` - Quick reference for structured outputs
- Added `FINAL_IMPLEMENTATION_SUMMARY.md` - Complete implementation summary
- Updated `README.md` with structured outputs section and examples
- Updated `COMPATIBILITY_NOTES.md` to reflect full structured output support
- Added troubleshooting section to README
- Added best practices guide
- Added changelog section

### Changed
- Enhanced README with comprehensive examples section
- Improved documentation structure with better navigation
- Updated all examples to show latest features

## [0.1.0] - 2025-11-20

### Added
- **Initial Release**: First stable version of llama-index-llms-grok
- **Token Counting**: Token usage tracking via `response.additional_kwargs`
  - Automatic extraction of prompt_tokens, completion_tokens, total_tokens
  - Works with all Grok models
  - Available for both sync and async methods
- **Model Support**: Support for all xAI Grok models
  - Grok 4.1 (fast-reasoning, fast-non-reasoning)
  - Grok 4 (fast-reasoning, fast-non-reasoning)
  - Grok Code (grok-code-fast-1)
  - Grok 3 (grok-3, grok-3-mini)
  - Grok 2 (grok-2-1212, grok-2-vision-1212)
- **Convenience Classes**: Easy-to-use model-specific classes
  - `GrokFast` - Fast non-reasoning model
  - `GrokReasoning` - Reasoning model with extended timeout
  - `GrokCode` - Code-optimized model
  - `GrokVision` - Vision-capable model
  - `Grok3` - Standard Grok 3
  - `Grok3Mini` - Lightweight Grok 3
- **Streaming Support**: Full streaming for all response types
  - `stream_chat()` - Streaming chat responses
  - `stream_complete()` - Streaming completions
  - `astream_chat()` - Async streaming chat
  - `astream_complete()` - Async streaming completion
- **Async Support**: Complete async/await support
  - `achat()` - Async chat
  - `acomplete()` - Async completion
  - All async methods properly implemented
- **Context Windows**: Dynamic context window detection
  - 2M tokens for Grok 4.1 models
  - 256K tokens for Code models
  - 131K tokens for Grok 3 models
  - 32K tokens for Vision models
- **Reasoning Content Extraction**: Automatic handling of `<thinking>` tags
  - Optional `show_reasoning` parameter
  - Reasoning content available in `additional_kwargs`
- **Examples**: Comprehensive example files
  - `examples/basic_usage.py` - Basic usage of all models
  - `examples/token_counting_example.py` - Token tracking examples

### Fixed
- Fixed Pydantic v2 compatibility for llama-index-core 0.14.8+
  - Proper use of `Field()` for public attributes
  - Proper use of `PrivateAttr()` for private attributes
  - Correct `__init__` implementation calling `super().__init__()`
- Fixed model names to match official xAI API
  - Updated to `grok-4-1-fast-reasoning` format
  - All model names verified against xAI documentation
- Fixed async method implementations
  - Implemented all required abstract methods from LLM base class

### Documentation
- Added comprehensive `README.md` with quick start guide
- Added `TOKEN_COUNTING_UPDATE.md` - Token counting implementation guide
- Added `COMPATIBILITY_NOTES.md` - Compatibility information and workarounds
- Added `FIXES_SUMMARY.md` - Detailed fix documentation
- Added `TESTING_AND_PUBLISHING.md` - Testing and publishing guide
- Added `MODELS_UPDATE.md` - Model naming update documentation
- Created extensive documentation (50+ pages)

### Dependencies
- `xai-sdk>=1.4.0,<2.0.0` - Official xAI SDK
- `llama-index-core>=0.14.8` - LlamaIndex core with Pydantic v2 support
- Python >=3.10
