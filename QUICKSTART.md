# Quick Start Guide

## Test Locally (Before Publishing to PyPI)

### 1. Install in Development Mode

```bash
cd /Users/jose.a.medina/Library/CloudStorage/Dropbox/py4e/llama_index_llms_grok

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install package in editable mode
pip install -e .

# Set API key (get from https://console.x.ai/)
export XAI_API_KEY='your_xai_api_key_here'
```

### 2. Test the Package

```bash
# Run the example
python examples/basic_usage.py

# Or quick Python test
python3 << 'EOF'
from llama_index_llms_grok import Grok
from llama_index.core.llms import ChatMessage

llm = Grok(model="grok-4.1-fast")
response = llm.complete("Say hello!")
print(f"✅ Success! Response: {response.text}")
EOF
```

### 3. Run Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Publish to Test PyPI (Optional but Recommended)

```bash
# Install build tools
pip install build twine

# Build package
python -m build

# Upload to Test PyPI
# (Get token from https://test.pypi.org/manage/account/token/)
python -m twine upload --repository testpypi dist/*

# Test installation from Test PyPI
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    llama-index-llms-grok
```

---

## Publish to Production PyPI

```bash
# Make sure you've tested everything first!

# Build (if not already built)
python -m build

# Upload to PyPI
# (Get token from https://pypi.org/manage/account/token/)
python -m twine upload dist/*

# Verify at https://pypi.org/project/llama-index-llms-grok/
```

---

## After Publishing - Test Installation

```bash
# In a fresh environment
python3 -m venv test_install
source test_install/bin/activate

# Install from PyPI
pip install llama-index-llms-grok

# Test
export XAI_API_KEY='your_key'
python -c "from llama_index_llms_grok import Grok; print('✅ Works!')"
```

---

## Troubleshooting

**Import errors?**
```bash
pip install -e .  # Make sure package is installed
```

**No XAI_API_KEY?**
```bash
export XAI_API_KEY='your_key_here'
```

**Build errors?**
```bash
# Use a virtual environment!
python3 -m venv venv
source venv/bin/activate
pip install build
python -m build
```

---

## Files Created/Modified

- ✅ Fixed `pyproject.toml` - Proper PEP 440 syntax, PyPI metadata
- ✅ Fixed `llama_index_llms_grok/grok.py` - Import fix, completed stream_chat
- ✅ Created `README.md` - Full documentation
- ✅ Created `LICENSE` - MIT license
- ✅ Created `.gitignore` - Python gitignore
- ✅ Created `MANIFEST.in` - Distribution manifest
- ✅ Created `tests/test_basic.py` - Test suite
- ✅ Created `examples/basic_usage.py` - Working examples
- ✅ Created `TESTING_AND_PUBLISHING.md` - Detailed guide
- ✅ Created `REVIEW_SUMMARY.md` - Complete review
- ✅ Created `QUICKSTART.md` - This file

**See REVIEW_SUMMARY.md for full details!**
