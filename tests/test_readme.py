"""The Python examples in the README run as they are written."""

import re
from pathlib import Path

import pytest

from llama_index_llms_grok import Grok

from .conftest import reply, tool_call

README = Path(__file__).parent.parent / "README.md"
EXAMPLES = re.findall(r"```python\n(.*?)```", README.read_text(), re.DOTALL)


def test_examples_are_found():
    assert len(EXAMPLES) == 7


@pytest.mark.parametrize("code", EXAMPLES)
def test_example(code, xai, monkeypatch, tmp_path):
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    client = {"api_key": "test-key", "api_host": xai.host}
    monkeypatch.setattr(Grok, "_client_kwargs", lambda self: client)
    monkeypatch.chdir(tmp_path)
    Path("photo.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\0" * 16)
    xai.citations = ["https://x.com/i/status/1"]
    if "multiply" in code:
        call = tool_call("multiply", '{"a": 1234, "b": 4567}')
        xai.answer(reply(tool_calls=[call]), reply("5635678"))
    elif "Person" in code:
        xai.answer(reply('{"name": "Alice", "age": 30}'))
    else:
        xai.answer(reply("An answer", reasoning_content="Because"))
    exec(compile(code, "README.md", "exec"), {"__name__": "__main__"})
    assert xai.requests
