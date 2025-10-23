import os

import pytest

from logillm.core.predict import Predict
from logillm.core.serialization import load_program, save_program
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat
from logillm.providers.factory import ProviderFactory


class QA(Signature):
    question: str = Input(description="Question")
    answer: str = Output(description="Answer")


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.openai
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not available")
async def test_predict_serialize_roundtrip_openai(tmp_path):
    provider = ProviderFactory.create_openai(
        api_key=os.getenv("OPENAI_API_KEY"), model="gpt-4o-mini"
    )
    predict = Predict(
        QA, provider=provider, adapter_format=AdapterFormat.JSON, temperature=0.0, max_tokens=32
    )

    # Run once to validate the pipeline works
    res1 = await predict(question="Say 'ok' in one word")
    assert res1.success is True
    assert isinstance(res1.get_output("answer"), str)

    # Save and load
    out_path = tmp_path / "prog_openai.json"
    save_program(predict, out_path, include_provider=True)
    loaded = load_program(out_path)
    assert isinstance(loaded, Predict)

    # Run the loaded program
    res2 = await loaded(question="Say 'ok' in one word")
    assert res2.success is True
    assert isinstance(res2.get_output("answer"), str)
