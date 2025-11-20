# Changelog

All notable changes to llama-index-llms-grok will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2024-11-20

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

## [0.1.1] - 2024-11-20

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

## [0.1.0] - 2024-11-20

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

## Release Notes

### Version 0.1.1 Highlights

This release adds **complete structured output support**, making Grok fully compatible with LlamaIndex's structured output features. The package now supports:

1. **LLMTextCompletionProgram** - Previously failing with `'Response' object is not iterable`
2. **as_structured_llm()** - Create LLMs that always return Pydantic models
3. **Direct structured_predict()** - Cleaner API for structured outputs
4. **Streaming structured outputs** - Stream partial Pydantic models as they're generated

This brings Grok to feature parity with OpenAI, Anthropic, and Gemini integrations.

### Version 0.1.0 Highlights

The initial release provides:

1. **Full LlamaIndex Integration** - Complete LLM interface implementation
2. **Token Counting** - Track token usage for all requests
3. **All Grok Models** - Support for latest models with proper naming
4. **Streaming & Async** - Full streaming and async/await support
5. **2M Context Windows** - Support for Grok 4.1's massive context window
6. **Reasoning Mode** - Native support for reasoning with `<thinking>` tags
7. **Comprehensive Documentation** - 50+ pages of guides and examples

## Upgrade Guide

### From 0.1.0 to 0.1.1

No breaking changes! All existing code continues to work. New features are additive:

```python
# OLD WAY (still works)
import json
response = llm.complete("Return JSON: {...}")
data = json.loads(response.text)

# NEW WAY (now also available)
person = llm.structured_predict(
    output_cls=Person,
    prompt=PromptTemplate("Extract: {text}"),
    text="..."
)
```

### Installation

```bash
# Upgrade to latest
pip install --upgrade llama-index-llms-grok

# Or install specific version
pip install llama-index-llms-grok==0.1.1
```

## Migration from Other Integrations

### From llama-index-llms-openai (OpenAI compatibility mode)

```python
# Before (OpenAI compatibility)
from llama_index.llms.openai import OpenAI
llm = OpenAI(
    api_key=xai_key,
    api_base="https://api.x.ai/v1",
    model="grok-beta"
)

# After (Native xAI SDK)
from llama_index_llms_grok import Grok
llm = Grok(api_key=xai_key)  # Automatic latest model selection
```

Benefits:
- ✅ Latest models immediately available
- ✅ Native reasoning mode support
- ✅ Better error messages
- ✅ Structured outputs support
- ✅ 2M context window support

## Support

- **Issues**: [GitHub Issues](https://github.com/josemedina/llama-index-llms-grok/issues)
- **Documentation**: [README.md](README.md)
- **xAI Documentation**: [docs.x.ai](https://docs.x.ai/)
- **LlamaIndex Documentation**: [docs.llamaindex.ai](https://docs.llamaindex.ai/)

## License

MIT License - see [LICENSE](LICENSE) file for details.
