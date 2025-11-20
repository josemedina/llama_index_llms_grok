# Publishing Guide - Version 0.1.1

## Pre-Publishing Checklist

### ✅ Version Update Complete

- [x] Version updated to 0.1.1 in `pyproject.toml`
- [x] Version updated to 0.1.1 in `llama_index_llms_grok/__init__.py`
- [x] Changelog added to `README.md`
- [x] `CHANGELOG.md` created with full release notes

### ✅ Code Complete

- [x] All features implemented
  - [x] `structured_predict()` method
  - [x] `astructured_predict()` method
  - [x] `stream_structured_predict()` method
  - [x] `astream_structured_predict()` method
  - [x] JSON schema generation helper
- [x] Token counting implemented
- [x] All Grok models supported
- [x] Streaming and async support complete

### ✅ Documentation Complete

- [x] `README.md` - Comprehensive with all examples
- [x] `CHANGELOG.md` - Full version history
- [x] `STRUCTURED_OUTPUTS.md` - Complete structured outputs guide
- [x] `STRUCTURED_OUTPUTS_SUMMARY.md` - Quick reference
- [x] `TOKEN_COUNTING_UPDATE.md` - Token counting guide
- [x] `COMPATIBILITY_NOTES.md` - Updated compatibility information
- [x] `TESTING_AND_PUBLISHING.md` - Original publishing guide
- [x] Examples created:
  - [x] `examples/basic_usage.py`
  - [x] `examples/token_counting_example.py`
  - [x] `examples/structured_outputs_example.py`

### ✅ Package Files

- [x] `pyproject.toml` - Updated with v0.1.1 and enhanced description
- [x] `LICENSE` - MIT license
- [x] `README.md` - Updated
- [x] `MANIFEST.in` - Package manifest
- [x] `.gitignore` - Proper gitignore

---

## Publishing Steps

### Step 1: Clean Previous Builds

```bash
cd /Users/jose.a.medina/Library/CloudStorage/Dropbox/py4e/llama_index_llms_grok

# Activate environment
conda activate py3113

# Clean previous builds
rm -rf dist/ build/ *.egg-info
```

### Step 2: Install Build Tools

```bash
# Install/upgrade build tools
pip install --upgrade build twine
```

### Step 3: Build the Package

```bash
# Build distribution packages
python -m build

# This creates:
# dist/llama_index_llms_grok-0.1.1-py3-none-any.whl
# dist/llama_index_llms_grok-0.1.1.tar.gz
```

### Step 4: Verify the Build

```bash
# Check the contents
tar -tzf dist/llama_index_llms_grok-0.1.1.tar.gz | head -20

# Should include:
# - llama_index_llms_grok/
# - llama_index_llms_grok/__init__.py
# - llama_index_llms_grok/grok.py
# - README.md
# - LICENSE
# - pyproject.toml
```

### Step 5: Test the Built Package (Optional but Recommended)

```bash
# Create a fresh test environment
python3 -m venv test_v0.1.1
source test_v0.1.1/bin/activate

# Install from wheel
pip install dist/llama_index_llms_grok-0.1.1-py3-none-any.whl

# Quick test
export XAI_API_KEY='your_key'
python -c "
from llama_index_llms_grok import Grok
from pydantic import BaseModel
from llama_index.core.prompts import PromptTemplate

class Test(BaseModel):
    value: str

llm = Grok()
# Test structured outputs (new in 0.1.1!)
result = llm.structured_predict(
    output_cls=Test,
    prompt=PromptTemplate('Extract: {text}'),
    text='hello world'
)
print(f'✅ Structured outputs working! Result: {result.value}')
"

# Clean up test environment
deactivate
rm -rf test_v0.1.1
```

### Step 6: Upload to Test PyPI (Recommended)

```bash
# Activate main environment
conda activate py3113

# Upload to Test PyPI
python -m twine upload --repository testpypi dist/*

# When prompted:
# Username: __token__
# Password: [Your Test PyPI API token]
```

### Step 7: Test Installation from Test PyPI

```bash
# Create test environment
python3 -m venv test_testpypi
source test_testpypi/bin/activate

# Install from Test PyPI
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    llama-index-llms-grok==0.1.1

# Test it works
export XAI_API_KEY='your_key'
python -c "
from llama_index_llms_grok import Grok, GrokFast
print('✅ Import successful')

# Test basic functionality
llm = GrokFast()
response = llm.complete('Say hello')
print(f'✅ Basic completion works: {response.text[:50]}')

# Test token counting
print(f'✅ Token counting: {response.additional_kwargs.get(\"total_tokens\")} tokens')

# Test structured outputs (new!)
from pydantic import BaseModel
from llama_index.core.program import LLMTextCompletionProgram

class Person(BaseModel):
    name: str

program = LLMTextCompletionProgram.from_defaults(
    output_cls=Person,
    llm=Grok(),
    prompt_template_str='Extract name: {text}'
)
result = program(text='Alice')
print(f'✅ Structured outputs work: {result.name}')
"

# Clean up
deactivate
rm -rf test_testpypi
```

### Step 8: Upload to Production PyPI

**⚠️ Only proceed after Test PyPI verification!**

```bash
# Activate environment
conda activate py3113

# Upload to production PyPI
python -m twine upload dist/*

# When prompted:
# Username: __token__
# Password: [Your PyPI API token]
```

### Step 9: Verify on PyPI

1. Visit https://pypi.org/project/llama-index-llms-grok/
2. Check version shows 0.1.1
3. Verify description and keywords display correctly
4. Check README renders properly
5. Verify all links work

### Step 10: Final Test from PyPI

```bash
# Create final test environment
python3 -m venv final_test
source final_test/bin/activate

# Install from production PyPI
pip install llama-index-llms-grok==0.1.1

# Comprehensive test
export XAI_API_KEY='your_key'
python -c "
from llama_index_llms_grok import (
    Grok, GrokFast, GrokReasoning, GrokCode, 
    GrokVision, Grok3, Grok3Mini
)
from pydantic import BaseModel
from llama_index.core.prompts import PromptTemplate
from llama_index.core.program import LLMTextCompletionProgram

print('✅ All imports successful')

# Test all convenience classes
for cls_name, cls in [
    ('Grok', Grok),
    ('GrokFast', GrokFast),
    ('GrokReasoning', GrokReasoning),
    ('GrokCode', GrokCode),
    ('Grok3', Grok3),
    ('Grok3Mini', Grok3Mini),
]:
    llm = cls()
    print(f'✅ {cls_name} initialized: {llm.model}')

# Test structured outputs
class Product(BaseModel):
    name: str
    price: float

llm = GrokFast()

# Method 1: structured_predict
product = llm.structured_predict(
    output_cls=Product,
    prompt=PromptTemplate('Extract: {text}'),
    text='iPhone costs 999'
)
print(f'✅ structured_predict works: {product.name} - ${product.price}')

# Method 2: LLMTextCompletionProgram
program = LLMTextCompletionProgram.from_defaults(
    output_cls=Product,
    llm=llm,
    prompt_template_str='Extract: {text}'
)
product2 = program(text='MacBook costs 1999')
print(f'✅ LLMTextCompletionProgram works: {product2.name} - ${product2.price}')

# Method 3: as_structured_llm
structured_llm = llm.as_structured_llm(output_cls=Product)
response = structured_llm.complete('iPad costs 599')
product3 = response.raw
print(f'✅ as_structured_llm works: {product3.name} - ${product3.price}')

print('\\n🎉 All tests passed! Version 0.1.1 is live and working!')
"

# Clean up
deactivate
rm -rf final_test
```

---

## Post-Publishing

### Announce the Release

1. **GitHub Release** (if using GitHub):
   - Create a new release tagged `v0.1.1`
   - Copy changelog from `CHANGELOG.md`
   - Highlight structured outputs feature

2. **Social Media** (optional):
   - Announce on Twitter/X
   - Share in relevant communities
   - Mention key features

3. **Documentation** (if applicable):
   - Update any external documentation
   - Update integration guides
   - Share examples

### Monitor

1. **PyPI Statistics**:
   - Monitor download counts
   - Check for reported issues

2. **GitHub Issues**:
   - Respond to user questions
   - Address bug reports quickly

3. **User Feedback**:
   - Collect feedback on structured outputs
   - Note any edge cases or improvements needed

---

## What's New in 0.1.1

### For Users

**The Big Feature**: Full Structured Output Support

```python
# Now you can do this!
from llama_index.core.program import LLMTextCompletionProgram
from pydantic import BaseModel
from llama_index_llms_grok import Grok

class Person(BaseModel):
    name: str
    age: int

llm = Grok()

# This works now (was broken in 0.1.0)
program = LLMTextCompletionProgram.from_defaults(
    output_cls=Person,
    llm=llm,
    prompt_template_str="Extract: {text}"
)

person = program(text="Alice is 30 years old")
print(person.name)  # "Alice"
```

### Key Improvements

1. **Fixed**: `'Response' object is not iterable` error
2. **Added**: `structured_predict()` method
3. **Added**: Streaming structured outputs
4. **Added**: Comprehensive documentation and examples
5. **Improved**: Better error handling and validation

---

## Quick Reference

### Build Command
```bash
python -m build
```

### Test PyPI Upload
```bash
python -m twine upload --repository testpypi dist/*
```

### Production PyPI Upload
```bash
python -m twine upload dist/*
```

### Install Latest
```bash
pip install --upgrade llama-index-llms-grok
```

---

## Troubleshooting

### Issue: "File already exists"

**Cause**: Version 0.1.1 already uploaded

**Solution**: Increment version to 0.1.2 and rebuild

### Issue: "Invalid distribution"

**Cause**: Problem with package structure

**Solution**:
1. Check `pyproject.toml` syntax
2. Verify all required files present
3. Rebuild package

### Issue: "Upload failed"

**Cause**: Network or authentication issue

**Solution**:
1. Check internet connection
2. Verify API token is correct
3. Ensure token has upload permissions

---

## Support

If you encounter issues during publishing:

1. Check `TESTING_AND_PUBLISHING.md` for detailed troubleshooting
2. Verify all files are present and correct
3. Test in a clean environment first
4. Check PyPI status page for outages

---

## Version Information

- **Current Version**: 0.1.1
- **Release Date**: 2024-11-20
- **Previous Version**: 0.1.0
- **Python**: >=3.10
- **Dependencies**:
  - xai-sdk>=1.4.0,<2.0.0
  - llama-index-core>=0.14.8

---

## Success Criteria

✅ Package builds without errors  
✅ All tests pass in clean environment  
✅ Test PyPI installation works  
✅ Production PyPI upload successful  
✅ Final installation test passes  
✅ PyPI page renders correctly  
✅ README displays properly  
✅ All features work as expected  

**Ready to publish version 0.1.1!** 🚀
