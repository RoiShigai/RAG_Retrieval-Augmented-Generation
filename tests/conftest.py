import pytest
import numpy as np
from numpy.typing import NDArray

from src.SLM.embedding import Embedder


class FakeEmbedder(Embedder):
    """Return fixed-size vectors without loading the external model."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.queries: list[str] = []
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> NDArray[np.float32]:
        self.batches.append(list(texts))
        self.texts.extend(texts)
        return np.zeros((len(texts), 384), dtype=np.float32)

    def embed_query(self, query: str) -> NDArray[np.float32]:
        self.queries.append(query)
        return np.zeros(384, dtype=np.float32)


@pytest.fixture
def embedder() -> Embedder:
    """Provide an in-memory embedder for indexing tests."""
    return FakeEmbedder()
