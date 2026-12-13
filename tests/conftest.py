import pytest

from src.SLM.embedding import Embedder


class FakeEmbedder(Embedder):
    """Return fixed-size vectors without loading the external model."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.queries: list[str] = []
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        self.texts.extend(texts)
        return [[0.0] * 384 for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.0] * 384


@pytest.fixture
def embedder() -> Embedder:
    """Provide an in-memory embedder for indexing tests."""
    return FakeEmbedder()
