import os

import pytest

from logillm import llm

requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY",
)


@pytest.mark.integration
@requires_openai
def test_image_caption_openai_from_url():
    # Pydantic logo used in pydantic-ai docs
    url = "https://iili.io/3Hs4FMg.png"
    caption = llm.image_caption(url, model="gpt-4o-mini", temperature=0.0, max_tokens=64)
    assert isinstance(caption, str)
    assert caption.strip() != ""
    # Heuristic: expect "Pydantic" to appear
    assert "pydantic" in caption.lower()


@pytest.mark.integration
@requires_openai
def test_image_caption_openai_from_file():
    # Use repository test image (small)
    path = "old/v1/tests.old/resources/test_image.png"
    if not os.path.exists(path):
        pytest.skip("Local test image not found")
    cap = llm.image_caption(path, model="gpt-4o-mini", temperature=0.0, max_tokens=64)
    assert isinstance(cap, str)
    assert cap.strip() != ""
