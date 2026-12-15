from typing import Any

import pytest
import sentence_transformers

from src.SLM.embedding import MODEL_NAME2, Embedder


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
        return [[0.5] * 384 for _ in texts]


def test_embedder_loads_once_and_encodes_plain_text(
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
        MODEL_NAME2,
    ]
    assert FakeSentenceTransformer.model_options["trust_remote_code"] is False
    assert FakeSentenceTransformer.encoded_texts == [
        "embedding backend check",
        "first document",
        "second document",
        "find this document",
    ]
    assert len(first[0]) == 384
    assert len(second[0]) == 384
    assert len(query) == 384
    assert FakeSentenceTransformer.encode_options["normalize_embeddings"]


def test_embedder_uses_cuda_when_available(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )

    Embedder()

    assert FakeSentenceTransformer.model_options["device"] == "cuda"


def test_embedder_falls_back_to_cpu_without_cuda_or_openvino(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    class CpuSentenceTransformer(FakeSentenceTransformer):
        def __init__(self, model_name: str, **kwargs: Any) -> None:
            if kwargs.get("backend") == "openvino":
                raise RuntimeError("OpenVINO unavailable")
            super().__init__(model_name, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sentence_transformers,
        "SentenceTransformer",
        CpuSentenceTransformer,
    )

    Embedder()

    assert CpuSentenceTransformer.model_options["device"] == "cpu"
