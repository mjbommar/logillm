import pytest

from logillm.core.adapters.chat import ChatAdapter
from logillm.core.adapters.factory import AdapterFactory
from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.core.adapters.markdown_adapter import MarkdownAdapter
from logillm.core.adapters.two_step import TwoStepAdapter
from logillm.core.adapters.xml_adapter import XMLAdapter
from logillm.core.adapters.yaml_adapter import YAMLAdapter
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output
from logillm.core.types import AdapterFormat, Prediction


class SimpleSig(Signature):
    text: str = Input(description="text to process")
    result: str = Output(description="result text")


class MultiSig(Signature):
    prompt: str = Input(description="user prompt")
    title: str = Output(description="short title")
    summary: str = Output(description="summary text")


@pytest.mark.unit
def test_markdown_adapter_parse_header_sections():
    sig = MultiSig()
    adapter = MarkdownAdapter(sig)

    md = """
    ### Title
    My Title

    ### Summary
    This is a summary.
    """.strip()

    pred = adapter.parse_result(md, agent_result=None)
    if not pred.success:
        # debug aid
        print("sections:", adapter._extract_markdown_sections(md))
        print("parsed:", adapter._parse_markdown_text(md))
        print("error:", pred.error)
    assert pred.success is True
    assert pred.outputs["title"] == "My Title"
    assert pred.outputs["summary"].startswith("This is a summary")


@pytest.mark.unit
def test_markdown_adapter_strict_unknown_keys():
    sig = MultiSig()
    adapter = MarkdownAdapter(sig, markdown_format_strict=True)

    md = """
    ### Title
    My Title

    ### Summary
    This is a summary.

    ### Extra
    Should not be here
    """.strip()

    pred = adapter.parse_result(md, agent_result=None)
    assert pred.success is False
    assert "Unexpected" in (pred.error or "")


@pytest.mark.unit
def test_markdown_adapter_streaming_partial():
    sig = MultiSig()
    adapter = MarkdownAdapter(sig)

    partial = """
    ### Title
    My Title
    """.strip()

    pred = adapter.parse_streaming_result(partial, is_complete=False)
    assert pred is not None
    assert pred.success is True
    assert pred.metadata.get("is_partial") is True
    assert pred.outputs.get("title") == "My Title"


@pytest.mark.unit
def test_xml_adapter_parse_basic_and_missing_root():
    sig = MultiSig()
    adapter = XMLAdapter(sig)

    # With root
    xml1 = """
    <response>
      <title>Alpha</title>
      <summary>Beta</summary>
    </response>
    """.strip()

    pred1 = adapter.parse_result(xml1, agent_result=None)
    assert pred1.success is True
    assert pred1.outputs["title"] == "Alpha"
    assert pred1.outputs["summary"] == "Beta"

    # Without root (fallback wrap)
    xml2 = """
    <title>Gamma</title>
    <summary>Delta</summary>
    """.strip()

    pred2 = adapter.parse_result(xml2, agent_result=None)
    assert pred2.success is True
    assert pred2.outputs["title"] == "Gamma"
    assert pred2.outputs["summary"] == "Delta"


@pytest.mark.unit
def test_xml_adapter_strict_unknown_tags():
    class TwoField(Signature):
        input: str = Input(description="in")
        a: str = Output()
        b: str = Output()

    sig = TwoField()
    adapter = XMLAdapter(sig, xml_format_strict=True)

    xml = """
    <response>
      <a>one</a>
      <b>two</b>
      <extra>noop</extra>
    </response>
    """.strip()

    pred = adapter.parse_result(xml, agent_result=None)
    assert pred.success is False
    assert "Unexpected" in (pred.error or "")


@pytest.mark.unit
def test_two_step_adapter_extraction(monkeypatch):
    class ExtractSig(Signature):
        text: str = Input()
        answer: str = Output()
        score: float = Output()

    # Original signature expects 'answer' and 'score'
    class Original(Signature):
        query: str = Input()
        answer: str = Output()
        score: float = Output()

    sig = Original()
    # Fake extraction model sentinel
    fake_model = object()
    adapter = TwoStepAdapter(sig, extraction_model=fake_model)

    # Monkeypatch ChatAdapter.create_agent and run_with_agent
    def fake_create_agent(self, model, **kwargs):
        assert model is fake_model
        return object()

    def fake_run_with_agent(self, agent, inputs: dict, **kwargs):
        # Verify extractor gets stage1 text
        assert "text" in inputs
        return Prediction(outputs={"answer": "ok", "score": 0.9}, success=True)

    monkeypatch.setattr(ChatAdapter, "create_agent", fake_create_agent)
    monkeypatch.setattr(ChatAdapter, "run_with_agent", fake_run_with_agent)

    # Stage-1 freeform text fed into parse_result
    pred = adapter.parse_result({"text": "freeform reasoning content"}, agent_result=None)
    assert pred.success is True
    assert pred.outputs["answer"] == "ok"
    assert isinstance(pred.outputs["score"], float)


@pytest.mark.unit
def test_factory_register_and_create_markdown_xml():
    sig = MultiSig()
    md = AdapterFactory.create(sig, AdapterFormat.MARKDOWN)
    assert isinstance(md, MarkdownAdapter)
    xml = AdapterFactory.create(sig, AdapterFormat.XML)
    assert isinstance(xml, XMLAdapter)


@pytest.mark.unit
def test_json_adapter_extracts_embedded_json():
    class Sig(Signature):
        text: str = Input()
        person: dict = Output()

    sig = Sig()
    adapter = JSONAdapter(sig, json_format_strict=False)
    body = (
        "Here is the result you asked for.\n\n"
        '```json\n{\n  "person": {\n \t"name": "Ada", \n \t"age": 30\n  }\n}\n```\n'
    )
    pred = adapter.parse_result(body, agent_result=None)
    assert pred.success is True
    assert isinstance(pred.outputs.get("person"), dict)


@pytest.mark.unit
def test_json_adapter_extracts_nested_object_for_field():
    class Sig(Signature):
        text: str = Input()
        person: dict = Output()

    sig = Sig()
    adapter = JSONAdapter(sig, json_format_strict=False)
    body = (
        "The model responded with structured content: person: {\n"
        "  'name': 'Ada Lovelace',\n  'age': 36,\n  'city': 'London'\n}\n"
    )
    pred = adapter.parse_result(body, agent_result=None)
    assert pred.success is True
    p = pred.outputs.get("person")
    assert isinstance(p, dict) and p.get("name") == "Ada Lovelace"


@pytest.mark.unit
def test_yaml_adapter_basic_and_strict_unknown():
    class Sig(Signature):
        text: str = Input()
        title: str = Output()
        summary: str = Output()

    sig = Sig()
    adapter = YAMLAdapter(sig, yaml_format_strict=True)

    body = (
        """
        ```yaml
        title: Hello
        summary: World
        ```
        """
    ).strip()

    pred_ok = adapter.parse_result(body, agent_result=None)
    assert pred_ok.success is True
    assert pred_ok.outputs["title"] == "Hello"
    assert pred_ok.outputs["summary"] == "World"

    body_extra = (
        """
        title: A
        summary: B
        extra: nope
        """
    ).strip()

    pred_bad = adapter.parse_result(body_extra, agent_result=None)
    assert pred_bad.success is False
    assert "Unexpected" in (pred_bad.error or "")

    # Factory creates YAML adapter
    fac = AdapterFactory.create(sig, AdapterFormat.YAML)
    assert isinstance(fac, YAMLAdapter)
