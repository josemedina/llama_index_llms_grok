# Compatibility Notes

## Token Counting

### ✅ FIXED: Token Usage Now Available

Token usage information is now properly exposed in the response `additional_kwargs`:

```python
from llama_index_llms_grok import Grok
from llama_index.core.llms import ChatMessage

llm = Grok()
response = llm.chat([ChatMessage(role="user", content="Hello!")])

# Token counts are in additional_kwargs
print(response.additional_kwargs)
# Output: {
#     'prompt_tokens': 10,
#     'completion_tokens': 25,
#     'total_tokens': 35
# }
```

### Token Counting Methods

#### Method 1: From Response (RECOMMENDED)

The most reliable way to get token counts for Grok models:

```python
response = llm.chat(messages)

prompt_tokens = response.additional_kwargs.get('prompt_tokens', 0)
completion_tokens = response.additional_kwargs.get('completion_tokens', 0)
total_tokens = response.additional_kwargs.get('total_tokens', 0)
```

#### Method 2: TokenCountingHandler (LIMITED SUPPORT)

The standard LlamaIndex `TokenCountingHandler` may have limited functionality with Grok models because:
- xAI SDK uses a different response format
- Token counts need to be extracted from the xAI response object
- The handler expects OpenAI-style response format

**If you need TokenCountingHandler**, use `response.additional_kwargs` as shown above for reliable counts.

### Token Counting Across Models

Token usage is available for all Grok models:
- ✅ `grok-4-1-fast-reasoning`
- ✅ `grok-4-1-fast-non-reasoning` 
- ✅ `grok-4-fast-reasoning`
- ✅ `grok-4-fast-non-reasoning`
- ✅ `grok-code-fast-1`
- ✅ `grok-3`
- ✅ `grok-3-mini`
- ✅ `grok-2-vision-1212`
- ✅ `grok-2-1212`

---

## Structured Outputs

### ✅ FULLY SUPPORTED (Updated 2024-11-20)

**Previous Issue:** `'Response' object is not iterable` - **NOW FIXED!**

Grok now has **FULL structured output support** with the following methods:
- ✅ `structured_predict()` - Direct structured prediction with Pydantic models
- ✅ `astructured_predict()` - Async structured prediction
- ✅ `stream_structured_predict()` - Streaming structured outputs
- ✅ `astream_structured_predict()` - Async streaming
- ✅ `LLMTextCompletionProgram` compatibility
- ✅ `as_structured_llm()` support

### Current Status

✅ **FULLY COMPATIBLE** - Grok models now work with all LlamaIndex structured output features!

### Usage (NEW!)

#### Method 1: Using structured_predict() (RECOMMENDED)

```python
from pydantic import BaseModel
from llama_index.core.prompts import PromptTemplate
from llama_index_llms_grok import Grok

class Person(BaseModel):
    name: str
    age: int
    occupation: str

llm = Grok()
prompt = PromptTemplate("Extract person info: {text}")

person = llm.structured_predict(
    output_cls=Person,
    prompt=prompt,
    text="John Smith is a 35-year-old software engineer"
)

print(person.name)  # "John Smith"
print(person.age)   # 35
```

#### Method 2: Using LLMTextCompletionProgram (NOW WORKS!)

```python
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel
from llama_index_llms_grok import Grok

class Person(BaseModel):
    name: str
    age: int
    occupation: str

llm = Grok()

# This now works without errors!
program = LLMTextCompletionProgram.from_defaults(
    output_cls=Person,
    llm=llm,
    prompt_template_str="Extract person info: {text}"
)

person = program(text="John Smith is a 35-year-old software engineer")
print(person)  # Person instance
```

#### Method 3: Using as_structured_llm()

```python
from llama_index_llms_grok import GrokFast

llm = GrokFast()

# Create structured LLM
structured_llm = llm.as_structured_llm(output_cls=Person)

# All responses are now structured
response = structured_llm.complete("Alice, 28, data scientist")
person = response.raw  # Pydantic Person instance
```

#### Method 4: Manual JSON Parsing (Still Supported)

If you prefer the old way, it still works:

```python
from llama_index_llms_grok import Grok
import json

llm = Grok()
response = llm.complete('Return JSON: {"name": "John", "age": 35, "occupation": "engineer"}')
data = json.loads(response.text)
person = Person(**data)
```

### Implementation Details

Structured outputs work by:
1. Generating JSON schema from Pydantic model
2. Adding schema instructions to the prompt
3. Parsing and validating the JSON response
4. Returning a typed Pydantic instance

See [`STRUCTURED_OUTPUTS.md`](STRUCTURED_OUTPUTS.md) for complete documentation.

---

## Streaming

### ✅ Fully Supported

Streaming works correctly for both chat and completion:

```python
from llama_index_llms_grok import Grok

llm = Grok()

# Stream chat
for chunk in llm.stream_chat(messages):
    print(chunk.delta, end="", flush=True)

# Stream completion
for chunk in llm.stream_complete(prompt):
    print(chunk.delta, end="", flush=True)
```

**Note:** Token counts may not be available until the final chunk in streaming responses.

---

## Async Operations

### ✅ Fully Supported

All async methods work correctly:

```python
import asyncio
from llama_index_llms_grok import Grok

async def main():
    llm = Grok()
    
    # Async chat
    response = await llm.achat(messages)
    
    # Async completion
    response = await llm.acomplete(prompt)
    
    # Async streaming
    async for chunk in await llm.astream_chat(messages):
        print(chunk.delta, end="", flush=True)

asyncio.run(main())
```

---

## Model-Specific Notes

### Reasoning Models

Reasoning models (`grok-4-1-fast-reasoning`, `grok-4-fast-reasoning`) return `<thinking>` blocks:

```python
from llama_index_llms_grok import GrokReasoning

llm = GrokReasoning(show_reasoning=False)  # Default: strips reasoning
response = llm.complete("Solve this logic puzzle...")

# Reasoning is available in additional_kwargs if captured
reasoning = response.additional_kwargs.get('reasoning_content')
```

### Code Models

Code generation models (`grok-code-fast-1`) are optimized for code:

```python
from llama_index_llms_grok import GrokCode

llm = GrokCode()
response = llm.complete("Write a Python function to calculate factorial")
print(response.text)  # Contains code
```

### Vision Models

Vision models (`grok-2-vision-1212`) support image understanding, but image input requires additional xAI SDK setup beyond this LlamaIndex integration.

---

## Comparison with Other Integrations

| Feature | Grok | OpenAI | Anthropic | Gemini |
|---------|------|--------|-----------|--------|
| Basic Chat | ✅ | ✅ | ✅ | ✅ |
| Streaming | ✅ | ✅ | ✅ | ✅ |
| Async | ✅ | ✅ | ✅ | ✅ |
| Token Counting | ✅ | ✅ | ✅ | ✅ |
| Structured Outputs | ⚠️ Limited | ✅ | ✅ | ✅ |
| Function Calling | ⚠️ Basic | ✅ | ✅ | ✅ |
| TokenCountingHandler | ⚠️ Partial | ✅ | ✅ | ✅ |

**Legend:**
- ✅ Fully Supported
- ⚠️ Partial/Limited Support
- ❌ Not Supported

---

## Best Practices

### 1. Always Use response.additional_kwargs for Token Counts

```python
# ✅ Recommended
response = llm.chat(messages)
tokens = response.additional_kwargs.get('total_tokens', 0)

# ❌ Avoid (may not work)
token_counter = TokenCountingHandler()
# May not get accurate counts for Grok
```

### 2. For Structured Data, Use Manual JSON Parsing

```python
# ✅ Recommended
prompt = "Return JSON: {\"name\": \"...\", \"age\": ...}"
response = llm.complete(prompt)
data = json.loads(response.text)

# ⚠️ May not work
from llama_index.core.program import LLMTextCompletionProgram
program = LLMTextCompletionProgram.from_defaults(llm=llm, ...)  # May fail
```

### 3. Set Appropriate Timeouts for Reasoning Models

```python
from llama_index_llms_grok import GrokReasoning

# ✅ Recommended
llm = GrokReasoning(timeout=3600)  # 1 hour for complex reasoning

# ❌ Avoid
llm = GrokReasoning()  # May timeout on complex tasks
```

### 4. Use Model-Specific Classes

```python
# ✅ Recommended
from llama_index_llms_grok import GrokFast, GrokCode

llm_fast = GrokFast()  # For speed
llm_code = GrokCode()  # For code generation

# ⚠️ Less optimal
llm = Grok(model="grok-4-1-fast-non-reasoning")
```

---

## Known Limitations

1. **Structured Outputs**: Limited support for `LLMTextCompletionProgram` and similar features
2. **TokenCountingHandler**: May not work perfectly; use `response.additional_kwargs` instead
3. **Function Calling**: Basic support only; complex tool usage may not work
4. **Image Input**: Vision models require additional setup beyond this integration
5. **Response Format**: xAI SDK format differs from OpenAI, affecting some LlamaIndex features

---

## Getting Help

If you encounter issues:

1. **Check Token Counts**: Use `response.additional_kwargs` for reliable counts
2. **Structured Outputs** | : Use `structured_predict()` or `LLMTextCompletionProgram` 
3. **Review Examples**: See `examples/` directory for working patterns
4. **Report Issues**: Open issues on the GitHub repository with:
   - Model used
   - Complete error message
   - Minimal reproduction code

---

## Version Information

- **Package Version**: 0.1.0
- **LlamaIndex Core**: >=0.14.8
- **xAI SDK**: >=1.4.0
- **Last Updated**: 2024-11-20
