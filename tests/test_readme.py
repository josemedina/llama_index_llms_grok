"""The Python examples in the README and the usage guide run as they are written."""

import re
from pathlib import Path

import pytest
from llama_index.core import Settings

from llama_index_llms_grok import Grok

from .conftest import generated_image, reply, tool_call

ROOT = Path(__file__).parent.parent
EXAMPLES = [
    pytest.param(code, id=f"{path.stem}-{number}")
    for path in (ROOT / "README.md", ROOT / "docs/usage.md")
    for number, code in enumerate(
        re.findall(r"```python\n(.*?)```", path.read_text(), re.DOTALL)
    )
]
CALLS = {
    "multiply": '{"a": 1234, "b": 4567}',
    "save_note": '{"title": "A", "summary": "B"}',
}


def test_examples_are_found():
    assert len(EXAMPLES) == 20


@pytest.mark.parametrize("code", EXAMPLES)
def test_example(code, xai, monkeypatch, tmp_path):
    client = {"api_key": "test-key", "api_host": xai.host}
    monkeypatch.setenv("XAI_API_KEY", "test-key")
    monkeypatch.setattr(Grok, "_client_kwargs", lambda self: client)
    monkeypatch.setattr(Settings, "_llm", None)
    monkeypatch.chdir(tmp_path)
    Path("photo.jpg").write_bytes(b"\xff\xd8\xff\xe0" + b"\0" * 16)
    Path("report.pdf").write_bytes(b"%PDF-1.4")
    xai.citations = ["https://x.com/i/status/1"]
    xai.server_side_tools = ["SERVER_SIDE_TOOL_X_SEARCH"]

    for name, arguments in CALLS.items():
        if f"def {name}(" in code:
            call = tool_call(name, arguments)
            xai.answer(reply(tool_calls=[call]), reply("Done"))
            break
    else:
        if "BaseModel" in code:
            xai.answer(*[reply('{"name": "Alice", "age": 30}')] * 2)
        elif "image_generation" in code:
            xai.answer(generated_image(b"\xff\xd8\xff\xe0"), reply("Done"))
        else:
            xai.answer(*[reply("An answer", reasoning_content="Because")] * 2)

    exec(compile(code, "example", "exec"), {"__name__": "__main__"})
    if "Settings" not in code:
        assert xai.requests


def test_links_between_sections():
    guide = (ROOT / "docs/usage.md").read_text()
    titles = re.findall(r"^## (.+)$", guide, re.MULTILINE)
    anchors = {re.sub(r"[^\w -]", "", t).lower().replace(" ", "-") for t in titles}
    links = re.findall(r"\]\(#([\w-]+)\)", guide)
    links += re.findall(r"docs/usage\.md#([\w-]+)\)", (ROOT / "README.md").read_text())
    assert set(links) == anchors
