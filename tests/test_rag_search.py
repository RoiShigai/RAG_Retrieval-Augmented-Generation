"""Tests for the current cache-aware RAG retrieval modes."""

from pathlib import Path
from typing import Sequence

import pytest

from Database.Database import Database
from Indexor.Embedding import RAGEmbedder
from RAG import RAG, RagError
from Indexor.TantivyIndex import TantivyIndex


class _SemanticEmbedder:
    """Produce deterministic vectors for the two test document topics."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> Sequence[Sequence[float]]:
        """Map alpha and beta document samples to distinct vectors."""
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * 384
            vector[0 if "alpha" in text.lower() else 1] = 1.0
            vectors.append(vector)
        return vectors

    def embed_query(self, query: str) -> Sequence[float]:
        """Map each test request to the alpha vector."""
        self.queries.append(query)
        return [1.0, *([0.0] * 383)]


def _create_corpus(tmp_path: Path) -> Path:
    """Create two small text documents for retrieval tests."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "alpha.txt").write_text("alpha topic", encoding="utf-8")
    (corpus / "beta.txt").write_text("beta topic", encoding="utf-8")
    return corpus


def test_tantivy_search_returns_matching_source_and_uses_cache(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Lexical results include source ranges and are cached per query."""
    corpus = _create_corpus(tmp_path)
    index_path = tmp_path / "tantivy"
    rag = RAG(
        tmp_path / "index.db",
        corpus,
        tmp_path / "cache",
        tantivy_path=index_path,
    )
    rag.index()
    calls = 0
    original_search = TantivyIndex.search

    def track_search(
            index: TantivyIndex, query: str, top_k: int
            ) -> list[tuple[str, float]]:
        nonlocal calls
        calls += 1
        return original_search(index, query, top_k)

    monkeypatch.setattr(TantivyIndex, "search", track_search)
    first = rag.search("alpha", 1)
    second = rag.search("alpha", 1)

    assert first == second
    assert len(first) == 1
    assert first[0].file_path.endswith("alpha.txt")
    assert first[0].first_character_index == 0
    assert first[0].last_character_index == len("alpha topic")
    assert calls == 1


def test_embedding_mode_is_vector_only_and_cache_is_mode_specific(
        tmp_path: Path,
        ) -> None:
    """Embedding search uses vectors and does not reuse lexical cache data."""
    corpus = _create_corpus(tmp_path)
    database_path = tmp_path / "index.db"
    cache_path = tmp_path / "cache"
    tantivy_path = tmp_path / "tantivy"
    embedder = _SemanticEmbedder()
    embedding_rag = RAG(
        database_path,
        corpus,
        cache_path,
        embedding=True,
        tantivy_path=tantivy_path,
        embedder=embedder,
    )
    embedding_rag.index()
    lexical_rag = RAG(
        database_path,
        corpus,
        cache_path,
        tantivy_path=tantivy_path,
    )

    assert lexical_rag.search("mystery", 1) == []
    results = embedding_rag.search("mystery", 1)

    assert len(results) == 1
    assert results[0].file_path.endswith("alpha.txt")
    assert embedder.queries == ["mystery"]


def test_database_version_invalidates_cached_search_after_reindex(
        tmp_path: Path,
        ) -> None:
    """Reindexing changed source text invalidates prior lexical results."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "guide.txt"
    source.write_text("alpha topic", encoding="utf-8")
    rag = RAG(
        tmp_path / "index.db",
        corpus,
        tmp_path / "cache",
        tantivy_path=tmp_path / "tantivy",
    )
    rag.index()

    assert len(rag.search("alpha", 1)) == 1
    source.write_text("beta topic", encoding="utf-8")
    rag.index()

    assert rag.search("alpha", 1) == []


def test_embedding_mode_rejects_chunks_without_vectors(
        tmp_path: Path,
        ) -> None:
    """Vector retrieval fails clearly when the database has no vectors."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "guide.txt").write_text("alpha topic", encoding="utf-8")
    database_path = tmp_path / "index.db"
    index_path = tmp_path / "tantivy"
    lexical_rag = RAG(
        database_path, corpus, tantivy_path=index_path
    )
    lexical_rag.index()
    embedding_rag = RAG(
        database_path,
        corpus,
        embedding=True,
        tantivy_path=index_path,
        embedder=_SemanticEmbedder(),
    )

    with pytest.raises(RagError, match="corresponding vectors"):
        embedding_rag.search("alpha", 1)


def test_database_vector_search_returns_chunks_in_distance_order(
        tmp_path: Path,
        ) -> None:
    """Vector search groups segment matches into ranked chunk results."""
    corpus = _create_corpus(tmp_path)
    embedder: RAGEmbedder = _SemanticEmbedder()
    rag = RAG(
        tmp_path / "index.db",
        corpus,
        embedding=True,
        tantivy_path=tmp_path / "tantivy",
        embedder=embedder,
    )
    rag.index()
    database = Database(tmp_path / "index.db")
    try:
        matches = database.search_vectors(
            _SemanticEmbedder().embed_query("alpha"), 2
        )
    finally:
        database.close()

    chunks = Database(tmp_path / "index.db")
    try:
        ranked_chunks = chunks.get_chunks_by_ids(
            [chunk_id for chunk_id, _distance in matches]
        )
    finally:
        chunks.close()

    assert len(matches) == 2
    assert Path(ranked_chunks[0].file_path).name == "alpha.txt"
