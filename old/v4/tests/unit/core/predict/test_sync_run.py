from logillm.core.predict import Predict
from logillm.core.types import Prediction
from logillm.providers.defaults import clear_default


class DummyProvider:
    def __init__(self):
        self.model = "dummy"
        self.captured = {}

    def get_adapter(self, signature, adapter_format=None, **kwargs):
        class _A:
            adapter_format = type("_fmt", (), {"value": "json"})()

            def get_system_prompt(self):
                return ""

        return _A()

    def predict(self, **kwargs):
        # Capture call and return a minimal Prediction-like object
        self.captured = kwargs
        return Prediction(outputs={"answer": "ok"}, success=True)


def test_predict_run_sync_merges_generation_params(monkeypatch):
    clear_default()

    dummy = DummyProvider()
    # Force default to our dummy instance
    monkeypatch.setattr("logillm.core.predict.create_openai_provider", lambda *a, **k: dummy)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    pred = Predict(
        "question -> answer",
        model="gpt-x",
        temperature=0.1,
        max_tokens=42,
    )

    out = pred.run(question="hi?")
    assert out.success is True

    called = dummy.captured
    assert called["signature"] is not None
    assert called["inputs"]["question"] == "hi?"
    gp = called.get("generation_params") or {}
    assert gp.get("temperature") == 0.1
    assert gp.get("max_tokens") == 42
