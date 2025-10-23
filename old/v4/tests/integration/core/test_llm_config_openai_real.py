import os

import pytest

from logillm import llm

requires_openai = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="Requires OPENAI_API_KEY",
)


@pytest.mark.integration
@requires_openai
def test_llm_with_default_openai_text():
    # Ensure we can set default provider via llm.with_default and run llm.text
    with llm.with_default("openai", model="gpt-4o-mini"):
        out = llm.text("Say 'ok' in one word", max_tokens=32, temperature=0.0)
        assert isinstance(out, str)
        assert len(out.strip()) > 0
