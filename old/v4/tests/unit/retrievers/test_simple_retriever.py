from logillm.retrievers import SimpleRetriever


def test_simple_retriever_basic():
    corpus = [
        {"id": "1", "text": "Paris is the capital of France."},
        {"id": "2", "text": "Berlin is the capital of Germany."},
        {"id": "3", "text": "Madrid is the capital of Spain."},
    ]
    r = SimpleRetriever(corpus)
    res = r.search("What is the capital of France?", k=2)
    assert len(res) >= 1
    assert res[0].doc_id == "1"
    assert "paris" in res[0].text.lower()
