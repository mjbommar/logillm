import pytest

from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.streaming_listeners import stream_with_listeners


class Story(Signature):
    task: str = Input(description="task")
    result: str = Output(description="story")


class _Collector:
    def __init__(self):
        self.started = False
        self.chunks = 0
        self.completed = False

    def on_start(self, info):
        self.started = True

    def on_chunk(self, chunk):
        self.chunks += 1

    def on_complete(self, final):
        self.completed = True

    def on_error(self, error):
        pass


@pytest.mark.requires_openai
@pytest.mark.asyncio
async def test_streaming_listeners_openai(rate_limited_openai_provider):
    provider = rate_limited_openai_provider()
    sig = Story()
    # Use provider streaming API and wrap with listeners
    listener = _Collector()
    wrapped = stream_with_listeners(
        provider.predict_stream(
            signature=Story, task="Write a short story about a friendly robot."
        ),
        [listener],
        start_info={"name": "test"},
    )
    total = 0
    async for chunk in wrapped:
        total += 1
    assert listener.started
    assert listener.completed
    assert listener.chunks == total
    assert total > 0
