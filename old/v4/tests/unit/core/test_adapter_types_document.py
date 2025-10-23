from logillm.core.adapters.json_adapter import JSONAdapter
from logillm.core.adapters.types import DocumentChunk
from logillm.core.signatures.base import Signature
from logillm.core.signatures.fields import Input, Output


class DocSig(Signature):
    text: str = Input(description="Long text")
    document: list[DocumentChunk] = Output(description="Chunks")


def test_json_adapter_document_coercion_from_string():
    adapter = JSONAdapter(DocSig())
    raw = {"document": """# Intro\nThis is the intro.\n# Details\nMore info here."""}
    pred = adapter.parse_result(raw, agent_result=None)
    assert pred.success
    chunks = pred.outputs.get("document")
    assert isinstance(chunks, list) and len(chunks) >= 2
    assert all(isinstance(c, DocumentChunk) for c in chunks)
    assert chunks[0].heading == "Intro"
