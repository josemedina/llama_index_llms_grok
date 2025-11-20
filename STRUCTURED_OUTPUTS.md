# Structured Outputs - Full Support Added! 🎉

## Overview

Grok now has **FULL structured output support**, enabling:
- ✅ `LLMTextCompletionProgram` compatibility
- ✅ `as_structured_llm()` method
- ✅ `structured_predict()` with Pydantic models
- ✅ Streaming structured outputs
- ✅ Async structured outputs

---

## What Was Implemented

### 1. Core Methods

#### `structured_predict()`
Main method for structured prediction with Pydantic models.

```python
def structured_predict(
    self,
    output_cls: Type[Model],
    prompt: PromptTemplate,
    llm_kwargs: Optional[Dict[str, Any]] = None,
    **prompt_args: Any,
) -> Model:
    """Returns a Pydantic model instance."""
```

#### `astructured_predict()`
Async version of structured prediction.

#### `stream_structured_predict()`
Streaming structured predictions (yields partial models).

#### `astream_structured_predict()`
Async streaming structured predictions.

---

## How It Works

### 1. JSON Schema Generation

The implementation automatically:
1. Extracts JSON schema from your Pydantic model
2. Adds schema instructions to the prompt
3. Sends to Grok with clear JSON formatting requirements

```python
# Your Pydantic model
class Person(BaseModel):
    name: str
    age: int

# Automatically becomes this prompt:
"""
[Your original prompt]

You must respond with valid JSON that matches this exact schema:
{
  "type": "object",
  "properties": {
    "name": {"type": "string"},
    "age": {"type": "integer"}
  },
  "required": ["name", "age"]
}

IMPORTANT:
- Return ONLY the JSON object, no other text
- Do not include markdown formatting or code blocks
- Ensure all required fields are present
"""
```

### 2. Response Parsing

The response is automatically:
1. Cleaned (removes markdown code blocks if present)
2. Parsed as JSON
3. Validated against your Pydantic model
4. Returned as a typed Pydantic instance

---

## Usage Examples

### Method 1: Direct `structured_predict()`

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
print(person.occupation)  # "software engineer"
```

### Method 2: `LLMTextCompletionProgram` (NOW WORKS!)

```python
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel
from llama_index_llms_grok import GrokFast

class Product(BaseModel):
    name: str
    price: float
    in_stock: bool

llm = GrokFast()

program = LLMTextCompletionProgram.from_defaults(
    output_cls=Product,
    llm=llm,
    prompt_template_str="Extract product info: {text}"
)

# This used to fail with "'Response' object is not iterable"
# Now it works perfectly!
product = program(text="iPhone 15 costs $999 and is available")

print(product.name)      # "iPhone 15"
print(product.price)     # 999.0
print(product.in_stock)  # True
```

### Method 3: `as_structured_llm()`

```python
from pydantic import BaseModel
from llama_index_llms_grok import Grok

class MovieReview(BaseModel):
    title: str
    rating: int
    summary: str

llm = Grok()

# Create structured LLM
structured_llm = llm.as_structured_llm(output_cls=MovieReview)

# All methods return structured outputs
response = structured_llm.complete(
    "Review: Inception is a 9/10 masterpiece about dreams within dreams"
)

# response.raw contains the Pydantic model
review = response.raw
print(review.title)    # "Inception"
print(review.rating)   # 9
print(review.summary)  # "masterpiece about dreams within dreams"
```

### Method 4: Streaming Structured Outputs

```python
from llama_index_llms_grok import Grok
from llama_index.core.prompts import PromptTemplate

llm = Grok()
prompt = PromptTemplate("Extract: {text}")

# Stream partial models as JSON is completed
for partial_person in llm.stream_structured_predict(
    output_cls=Person,
    prompt=prompt,
    text="Alice Johnson, 28, data scientist"
):
    print(f"Streaming: {partial_person.name if partial_person.name else '...'}")
```

---

## Complex Examples

### Nested Pydantic Models

```python
from pydantic import BaseModel
from typing import List

class Address(BaseModel):
    street: str
    city: str
    state: str
    zip_code: str

class Company(BaseModel):
    name: str
    founded_year: int
    employee_count: int
    headquarters: Address
    departments: List[str]

llm = Grok()
prompt = PromptTemplate("Extract company info: {text}")

company = llm.structured_predict(
    output_cls=Company,
    prompt=prompt,
    text="""
    TechCorp was founded in 2010 and has 500 employees.
    They're located at 123 Main St, San Francisco, CA 94105.
    Main departments: Engineering, Sales, Marketing
    """
)

print(company.name)  # "TechCorp"
print(company.headquarters.city)  # "San Francisco"
print(company.departments)  # ["Engineering", "Sales", "Marketing"]
```

### With LlamaIndex Query Engines

```python
from llama_index.core import VectorStoreIndex, Document
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel
from llama_index_llms_grok import GrokFast

class PersonInfo(BaseModel):
    name: str
    age: int
    expertise: str

# Create documents
docs = [
    Document(text="Alice is 30 and an expert in machine learning"),
    Document(text="Bob is 25 and specializes in web development"),
]

# Create index with Grok
llm = GrokFast()
index = VectorStoreIndex.from_documents(docs)

# Query and extract structured data
query_engine = index.as_query_engine(llm=llm)
response = query_engine.query("Who is the ML expert?")

# Parse response with structured output
program = LLMTextCompletionProgram.from_defaults(
    output_cls=PersonInfo,
    llm=llm,
    prompt_template_str="Extract person info: {text}"
)

person = program(text=str(response))
print(f"{person.name} is {person.age} years old")
```

---

## Before vs After

### ❌ Before (Error)

```python
from llama_index.core.program import LLMTextCompletionProgram
from llama_index_llms_grok import Grok

program = LLMTextCompletionProgram.from_defaults(
    output_cls=Person,
    llm=Grok(),
    prompt_template_str="Extract: {text}"
)

person = program(text="Alice, 30")
# ERROR: 'Response' object is not iterable
```

### ✅ After (Works!)

```python
from llama_index.core.program import LLMTextCompletionProgram
from llama_index_llms_grok import Grok

program = LLMTextCompletionProgram.from_defaults(
    output_cls=Person,
    llm=Grok(),
    prompt_template_str="Extract: {text}"
)

person = program(text="Alice, 30")
# SUCCESS: person = Person(name="Alice", age=30, occupation="Unknown")
print(person.name)  # "Alice"
```

---

## Dual Functionality

The package now supports **both** approaches:

### Approach 1: Manual JSON Parsing (Still Works)

```python
import json
from llama_index_llms_grok import Grok

llm = Grok()
response = llm.complete('Return JSON: {"name": "Alice", "age": 30}')
data = json.loads(response.text)
```

### Approach 2: Structured Outputs (New!)

```python
from pydantic import BaseModel
from llama_index.core.prompts import PromptTemplate
from llama_index_llms_grok import Grok

class Person(BaseModel):
    name: str
    age: int

llm = Grok()
person = llm.structured_predict(
    output_cls=Person,
    prompt=PromptTemplate("Extract: {text}"),
    text="Alice is 30"
)
```

**Both work, but structured outputs are cleaner and more reliable!**

---

## Error Handling

### Automatic JSON Cleaning

The implementation handles common response formats:

```python
# Handles plain JSON
{"name": "Alice", "age": 30}

# Handles markdown code blocks
```json
{"name": "Alice", "age": 30}
```

# Handles mixed content
Here's the data: ```{"name": "Alice", "age": 30}```
```

### Validation Errors

```python
try:
    person = llm.structured_predict(
        output_cls=Person,
        prompt=prompt,
        text="Extract person from this text"
    )
except ValueError as e:
    print(f"Failed to parse structured output: {e}")
    # Error includes the raw response for debugging
```

---

## Performance Considerations

### Model Recommendations

- **Best for structured outputs**: `grok-4-1-fast-non-reasoning` (fast, accurate)
- **Good for complex nested structures**: `grok-4-1-fast-reasoning`
- **Budget option**: `grok-3-mini`

```python
from llama_index_llms_grok import GrokFast, GrokReasoning

# Fast structured outputs
llm_fast = GrokFast()  # Uses grok-4-1-fast-non-reasoning

# Complex reasoning required
llm_reasoning = GrokReasoning()  # Uses grok-4-1-fast-reasoning
```

### Token Usage

Structured outputs add JSON schema to prompts, increasing token usage:

```python
response = llm.structured_predict(...)

# Check token usage
tokens = response.additional_kwargs.get('total_tokens', 0)
print(f"Used {tokens} tokens (includes schema instructions)")
```

---

## Comparison with Other Providers

| Feature | Grok (Now) | OpenAI | Anthropic | Gemini |
|---------|-----------|--------|-----------|--------|
| `structured_predict()` | ✅ | ✅ | ✅ | ✅ |
| `LLMTextCompletionProgram` | ✅ | ✅ | ✅ | ✅ |
| `as_structured_llm()` | ✅ | ✅ | ✅ | ✅ |
| Streaming structured | ✅ | ✅ | ✅ | ✅ |
| JSON schema validation | ✅ | ✅ | ✅ | ✅ |
| Nested models | ✅ | ✅ | ✅ | ✅ |

**Grok is now on par with other major providers!** 🎉

---

## Testing

### Run Examples

```bash
cd /Users/jose.a.medina/Library/CloudStorage/Dropbox/py4e/llama_index_llms_grok

# Activate environment
conda activate py3113

# Run structured outputs examples
python examples/structured_outputs_example.py
```

### Test in Your Application

```python
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel
from llama_index_llms_grok import Grok

class TestModel(BaseModel):
    field1: str
    field2: int

# This should now work without errors!
program = LLMTextCompletionProgram.from_defaults(
    output_cls=TestModel,
    llm=Grok(),
    prompt_template_str="Extract: {data}"
)

result = program(data="test value and 42")
assert isinstance(result, TestModel)
print("✅ Structured outputs working!")
```

---

## Migration Guide

### If You Were Using Manual JSON Parsing

**No changes required** - your existing code still works!

But you can optionally upgrade to structured outputs:

```python
# OLD CODE (still works)
import json
response = llm.complete("Return JSON: {...}")
data = json.loads(response.text)
person = Person(**data)

# NEW CODE (recommended)
person = llm.structured_predict(
    output_cls=Person,
    prompt=prompt,
    text="..."
)
```

### If LLMTextCompletionProgram Was Failing

Simply update your package and it will work!

```bash
pip install --upgrade llama-index-llms-grok
```

Then your existing code works without changes:

```python
# This code that was failing before now works!
program = LLMTextCompletionProgram.from_defaults(
    output_cls=YourModel,
    llm=Grok(),
    prompt_template_str="..."
)
result = program(...)  # ✅ Works!
```

---

## Implementation Details

### Methods Added

1. **`_generate_json_schema_prompt()`** - Generates schema from Pydantic model
2. **`structured_predict()`** - Main structured prediction method
3. **`astructured_predict()`** - Async version
4. **`stream_structured_predict()`** - Streaming version
5. **`astream_structured_predict()`** - Async streaming version

### How LlamaIndex Uses These

LlamaIndex's `StructuredLLM` wrapper automatically calls:
1. `structured_predict()` for `chat()` and `complete()`
2. `stream_structured_predict()` for `stream_chat()`
3. `astructured_predict()` for async methods

This enables full compatibility with:
- `LLMTextCompletionProgram`
- `as_structured_llm()`
- Any other LlamaIndex feature expecting structured outputs

---

## Best Practices

### 1. Use Type Hints

```python
from pydantic import BaseModel, Field

class Person(BaseModel):
    """Information about a person."""  # Helps the LLM understand
    name: str = Field(description="Full name")
    age: int = Field(description="Age in years", ge=0, le=150)
    occupation: str = Field(description="Current job title")
```

### 2. Provide Clear Prompts

```python
# ❌ Vague
prompt = PromptTemplate("Extract: {text}")

# ✅ Clear
prompt = PromptTemplate(
    "Extract the person's name, age, and occupation from this text: {text}"
)
```

### 3. Handle Validation Errors

```python
from pydantic import ValidationError

try:
    person = llm.structured_predict(output_cls=Person, ...)
except ValueError as e:
    # Parsing failed
    print(f"Could not parse: {e}")
except ValidationError as e:
    # Pydantic validation failed
    print(f"Invalid data: {e}")
```

### 4. Use Appropriate Models

```python
# For simple extractions
llm = GrokFast()  # Fast, efficient

# For complex reasoning
llm = GrokReasoning()  # Better accuracy for complex structures
```

---

## Troubleshooting

### Issue: "Failed to parse structured output"

**Cause**: LLM returned invalid JSON or didn't follow schema

**Solutions**:
1. Make your prompt more explicit
2. Use a reasoning model for complex structures
3. Add examples to your prompt
4. Check the error message for the raw response

### Issue: Pydantic validation errors

**Cause**: JSON structure doesn't match Pydantic model

**Solutions**:
1. Make fields optional: `name: Optional[str] = None`
2. Add default values: `age: int = 0`
3. Use `Field` descriptions to guide the LLM

### Issue: Inconsistent results

**Solutions**:
1. Set temperature lower: `llm_kwargs={"temperature": 0.1}`
2. Be more specific in prompts
3. Use non-reasoning model for deterministic outputs

---

## Summary

✅ **What's New:**
- Full `LLMTextCompletionProgram` support
- `as_structured_llm()` compatibility
- Direct `structured_predict()` method
- Streaming and async support

✅ **What's Fixed:**
- `'Response' object is not iterable` error
- Structured outputs now work with all LlamaIndex features

✅ **What's Maintained:**
- Backwards compatibility with manual JSON parsing
- All existing features still work

🎉 **Grok now has complete structured output support on par with OpenAI, Anthropic, and Gemini!**

---

## Version

- **Feature Added**: 2024-11-20
- **Package Version**: 0.1.1
- **Compatible with**:
  - llama-index-core >= 0.14.8
  - xai-sdk >= 1.4.0
