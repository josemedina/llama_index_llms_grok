"""A local stand-in for xAI's gRPC API.

The tests run the real xai-sdk client against it, so what is checked is the request
that goes over the wire. Nothing leaves the machine.
"""

import base64
import json
from concurrent import futures

import grpc
import pytest
from xai_sdk.chat import chat_pb2, usage_pb2
from xai_sdk.proto import chat_pb2_grpc, sample_pb2

from llama_index_llms_grok import Grok

COST_USD = 0.0125
TICKS_PER_USD = 10_000_000_000


def reply(content="", *, tool_calls=(), **message):
    """One assistant output."""
    return chat_pb2.CompletionMessage(
        role=chat_pb2.ROLE_ASSISTANT, content=content, tool_calls=tool_calls, **message
    )


def tool_call(
    name, arguments, id="call_1", type=chat_pb2.TOOL_CALL_TYPE_CLIENT_SIDE_TOOL
):
    return chat_pb2.ToolCall(
        id=id,
        type=type,
        function=chat_pb2.FunctionCall(name=name, arguments=arguments),
    )


def generated_image(data, mime_type="image/png"):
    """The outputs of a request in which Grok generates an image."""
    call = tool_call(
        "imagine_text_to_image",
        '{"prompt": "x"}',
        "img_1",
        chat_pb2.TOOL_CALL_TYPE_IMAGE_GENERATION_TOOL,
    )
    call.status = chat_pb2.TOOL_CALL_STATUS_COMPLETED
    url = f"data:{mime_type};base64,{base64.b64encode(data).decode()}"
    result = {"__type": "image_generation_result", "result": url}
    return [
        reply(tool_calls=[call]),
        chat_pb2.CompletionMessage(
            role=chat_pb2.ROLE_TOOL, content=json.dumps(result), tool_calls=[call]
        ),
        reply("Here it is"),
    ]


class FakeXAI(chat_pb2_grpc.ChatServicer):
    """Answers with `replies`, in order, and keeps every request it gets.

    A reply is a list of outputs: more than one is what xAI sends when it runs
    server-side tools.
    """

    def __init__(self):
        self.requests = []
        self.replies = []
        self.citations = []
        self.server_side_tools = []
        self.barrier = None

    def answer(self, *replies):
        self.replies = [r if isinstance(r, list) else [r] for r in replies]

    @property
    def request(self):
        return self.requests[-1]

    def _usage(self):
        return usage_pb2.SamplingUsage(
            prompt_tokens=11,
            completion_tokens=7,
            reasoning_tokens=5,
            total_tokens=23,
            cached_prompt_text_tokens=3,
            cost_in_usd_ticks=int(COST_USD * TICKS_PER_USD),
            server_side_tools_used=self.server_side_tools,
        )

    def GetCompletion(self, request, context):
        self.requests.append(request)
        if self.barrier:
            self.barrier.wait()
        return chat_pb2.GetChatCompletionResponse(
            id="resp_1",
            model=request.model,
            outputs=[
                chat_pb2.CompletionOutput(
                    index=i, message=message, finish_reason=sample_pb2.REASON_STOP
                )
                for i, message in enumerate(self.replies.pop(0))
            ],
            usage=self._usage(),
            citations=self.citations,
            service_tier=request.service_tier,
        )

    def CompactContext(self, request, context):
        self.requests.append(request)
        return chat_pb2.CompactContextResponse(
            id="cmp_1",
            encrypted_content="COMPACTED",
            dropped_message_count=len(request.input),
            usage=self._usage(),
        )

    def GetCompletionChunk(self, request, context):
        self.requests.append(request)
        for i, message in enumerate(self.replies.pop(0)):
            deltas = [
                {"reasoning_content": w} for w in _pieces(message.reasoning_content)
            ]
            deltas += [{"content": w} for w in _pieces(message.content)]
            # xAI sends each function call whole, in a single chunk.
            deltas += [{"tool_calls": [call]} for call in message.tool_calls]
            deltas += [{"citations": message.citations}]
            deltas += [{"encrypted_content": message.encrypted_content}]
            if message.role == chat_pb2.ROLE_TOOL:  # these come whole
                deltas = [
                    {"content": message.content, "tool_calls": message.tool_calls}
                ]
            for delta in deltas:
                yield chat_pb2.GetChatCompletionChunk(
                    id="resp_1",
                    model=request.model,
                    outputs=[
                        chat_pb2.CompletionOutputChunk(
                            index=i,
                            delta=chat_pb2.Delta(role=message.role, **delta),
                        )
                    ],
                )
        yield chat_pb2.GetChatCompletionChunk(
            id="resp_1",
            model=request.model,
            usage=self._usage(),
            citations=self.citations,
            service_tier=request.service_tier,
        )


def _pieces(text, size=4):
    return [text[i : i + size] for i in range(0, len(text), size)]


@pytest.fixture
def xai():
    fake = FakeXAI()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    chat_pb2_grpc.add_ChatServicer_to_server(fake, server)
    port = server.add_secure_port("localhost:0", grpc.local_server_credentials())
    server.start()
    fake.host = f"localhost:{port}"
    yield fake
    server.stop(None)


@pytest.fixture
def make_llm(xai):
    def make(cls=Grok, **kwargs):
        return cls(api_key="test-key", api_host=xai.host, **kwargs)

    return make


@pytest.fixture
def llm(make_llm):
    return make_llm()
