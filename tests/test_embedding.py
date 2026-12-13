from typing import Any

import pytest
import sentence_transformers

from src.SLM.embedding import Embedder


class FakeSentenceTransformer:
    """Record model construction and return a small predictable matrix."""

    model_names: list[str] = []
    model_options: dict[str, Any] = {}
    encoded_texts: list[str] = []
    encode_options: dict[str, Any] = {}

    def __init__(self, model_name: str, **_kwargs: Any) -> None:
        self.model_names.append(model_name)
        type(self).model_options = _kwargs

    def encode(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        self.encoded_texts.extend(texts)
        type(self).encode_options = kwargs
        return [[0.5] * 768 for _ in texts]


def test_embedder_loads_once_and_encodes_document_prefix(
        monkeypatch: pytest.MonkeyPatch) -> None:
    FakeSentenceTransformer.model_names = []
    FakeSentenceTransformer.model_options = {}
    FakeSentenceTransformer.encoded_texts = []
    FakeSentenceTransformer.encode_options = {}
    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )

    embedder = Embedder()
    first = embedder.embed_documents(["first document"])
    second = embedder.embed_documents(["second document"])
    query = embedder.embed_query("find this document")

    assert FakeSentenceTransformer.model_names == [
        "nomic-ai/nomic-embed-text-v1.5",
    ]
    assert FakeSentenceTransformer.model_options["trust_remote_code"] is False
    assert FakeSentenceTransformer.encoded_texts == [
        "search_document: first document",
        "search_document: second document",
        "search_query: find this document",
    ]
    assert len(first[0]) == 768
    assert len(second[0]) == 768
    assert len(query) == 768
    assert FakeSentenceTransformer.encode_options["normalize_embeddings"]
