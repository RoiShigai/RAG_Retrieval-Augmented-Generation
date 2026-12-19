"""Tests for the current cache-aware RAG retrieval modes."""

from pathlib import Path
import hashlib
import json
from typing import NoReturn, Sequence

import pytest

from Chunker.Chunk import Chunk, ChunkType
from Database.Database import Database
from Helper.Helper.JsonHandlerLib import create_json_file
from Indexor.Embedding import RAGEmbedder
from Indexor.Indexor import Indexor
from Model import MinimalSearchResults
from RAG import RAG, RagError
from Indexor.TantivyIndex import (
    SCHEMA_VERSION_FILE,
    TANTIVY_SCHEMA_VERSION,
    TantivyIndex,
)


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

    def reject_candidate_fetch(
            _database: Database, _chunk_ids: Sequence[str]
            ) -> NoReturn:
        raise AssertionError("BM25 candidates should come from Tantivy")

    def track_search(
            index: TantivyIndex,
            query: str,
            top_k: int,
            database: Database,
            ) -> list[tuple[str, float]]:
        nonlocal calls
        calls += 1
        return original_search(index, query, top_k, database)

    monkeypatch.setattr(TantivyIndex, "search", track_search)
    monkeypatch.setattr(
        Database, "get_chunks_by_ids", reject_candidate_fetch
    )
    first = rag.search("alpha", 1)
    second = rag.search("alpha", 1)

    assert first == second
    assert len(first) == 1
    assert first[0].file_path.endswith("alpha.txt")
    assert first[0].first_character_index == 0
    assert first[0].last_character_index == len("alpha topic")
    assert calls == 1


def test_index_rebuilds_legacy_tantivy_schema_from_database(
        tmp_path: Path,
        ) -> None:
    """Indexing migrates an unstored-token Tantivy index from SQLite data."""
    corpus = _create_corpus(tmp_path)
    database_path = tmp_path / "index.db"
    tantivy_path = tmp_path / "tantivy"
    rag = RAG(
        database_path,
        corpus,
        tantivy_path=tantivy_path,
    )
    rag.index()
    version_path = tantivy_path / SCHEMA_VERSION_FILE
    assert version_path.read_text(encoding="utf-8") == (
        TANTIVY_SCHEMA_VERSION
    )
    version_path.unlink()

    migrating_rag = RAG(
        database_path,
        corpus,
        tantivy_path=tantivy_path,
    )
    migrating_rag.index()

    assert version_path.read_text(encoding="utf-8") == (
        TANTIVY_SCHEMA_VERSION
    )
    assert len(migrating_rag.search("alpha", 1)) == 1


def test_tantivy_normalizes_identifiers_and_uses_legacy_term_boost(
        tmp_path: Path,
        ) -> None:
    """Code identifiers split and non-stopwords outrank stopword matches."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "code.py").write_text(
        "def getNumNewMatchedTokens():\n    return 1\n",
        encoding="utf-8",
    )
    (corpus / "stop.txt").write_text("the", encoding="utf-8")
    (corpus / "rare.txt").write_text("rareword", encoding="utf-8")
    rag = RAG(
        tmp_path / "index.db",
        corpus,
        tantivy_path=tmp_path / "tantivy",
    )
    rag.index()

    identifier_results = rag.search("newMatched", 1)
    weighted_results = rag.search("the rareword", 2)

    assert identifier_results[0].file_path.endswith("code.py")
    assert weighted_results[0].file_path.endswith("rare.txt")
    assert weighted_results[1].file_path.endswith("stop.txt")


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


def test_database_revision_persists_and_advances_on_index_changes(
        tmp_path: Path,
        ) -> None:
    """The revision survives reopening and changes only after index work."""
    corpus = _create_corpus(tmp_path)
    database_path = tmp_path / "index.db"
    index_path = tmp_path / "tantivy"
    database = Database(database_path)
    initial_revision = database.get_database_version()
    indexor = Indexor(database, tantivy_path=index_path)

    try:
        indexor.generate_chunks(corpus, include_existing=False)
        indexed_revision = database.get_database_version()
        assert int(indexed_revision) > int(initial_revision)
        database.close()

        database = Database(database_path)
        assert database.get_database_version() == indexed_revision
        indexor = Indexor(database, tantivy_path=index_path)
        indexor.generate_chunks(corpus, include_existing=False)
        assert database.get_database_version() == indexed_revision

        (corpus / "alpha.txt").write_text(
            "alpha topic changed", encoding="utf-8"
        )
        indexor.generate_chunks(corpus, include_existing=False)
        changed_revision = database.get_database_version()
        assert int(changed_revision) > int(indexed_revision)

        (corpus / "beta.txt").unlink()
        indexor.generate_chunks(corpus, include_existing=False)
        assert int(database.get_database_version()) > int(changed_revision)
    finally:
        database.close()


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


def test_embedding_index_repairs_legacy_empty_chunks(
        tmp_path: Path,
        ) -> None:
    """Empty legacy chunks do not fail vector coverage and are replaced."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source_path = corpus / "guide.txt"
    source = "alpha topic"
    source_path.write_text(source, encoding="utf-8")
    database_path = tmp_path / "index.db"
    database = Database(database_path)
    database.replace_file(
        source_path,
        hashlib.sha256(source.encode("utf-8")).hexdigest(),
        source_path.stat().st_mtime,
        source,
        [Chunk(
            id=0,
            file_path=source_path,
            start=0,
            end=0,
            chunk_type=ChunkType.TEXT_SECTION,
            parent_id=None,
            tokens=["guide", "text"],
        )],
        ["legacy-empty"],
        [[]],
    )

    assert database.get_chunk_vector_coverage() == (0, 0)
    assert database.file_has_empty_chunks(source_path)
    database.close()

    rag = RAG(
        database_path,
        corpus,
        embedding=True,
        tantivy_path=tmp_path / "tantivy",
        embedder=_SemanticEmbedder(),
    )
    rag.index()
    repaired_database = Database(database_path)
    try:
        assert repaired_database.get_chunk_vector_coverage() == (1, 1)
        assert not repaired_database.file_has_empty_chunks(source_path)
    finally:
        repaired_database.close()
    assert len(rag.search("alpha", 1)) == 1


def test_vector_search_caps_sqlite_vec_candidate_count(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Vector search stays under sqlite-vec's 4096-neighbor limit."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "guide.txt").write_text("alpha topic", encoding="utf-8")
    database_path = tmp_path / "index.db"
    rag = RAG(
        database_path,
        corpus,
        embedding=True,
        tantivy_path=tmp_path / "tantivy",
        embedder=_SemanticEmbedder(),
    )
    rag.index()
    database = Database(database_path)

    def report_large_segment_count(_database: Database) -> int:
        return 5000

    monkeypatch.setattr(
        Database, "get_embedding_count", report_large_segment_count
    )
    try:
        matches = database.search_vectors(
            [1.0, *([0.0] * 383)], 1
        )
    finally:
        database.close()

    assert len(matches) == 1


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


@pytest.mark.parametrize("embedding", [False, True])
def test_search_dataset_preserves_order_and_reuses_query_cache(
        tmp_path: Path,
        embedding: bool,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Dataset retrieval uses search in order and caches repeated queries."""
    corpus = _create_corpus(tmp_path)
    dataset_path = tmp_path / "questions.json"
    dataset_path.write_text(json.dumps({
        "rag_questions": [
            {"question_id": "beta-id", "question": "beta"},
            {"question_id": "alpha-id", "question": "alpha"},
            {"question_id": "beta-again", "question": "beta"},
        ],
    }), encoding="utf-8")
    embedder = _SemanticEmbedder()
    rag = RAG(
        tmp_path / "index.db",
        corpus,
        tmp_path / "cache",
        embedding=embedding,
        tantivy_path=tmp_path / "tantivy",
        embedder=embedder,
    )
    rag.index()
    version_calls = 0
    original_version = Database.get_database_version
    tantivy_calls = 0
    original_tantivy_search = TantivyIndex.search

    def track_version(database: Database) -> str:
        nonlocal version_calls
        version_calls += 1
        return original_version(database)

    def track_tantivy_search(
            index: TantivyIndex,
            query: str,
            top_k: int,
            database: Database,
            ) -> list[tuple[str, float]]:
        nonlocal tantivy_calls
        tantivy_calls += 1
        return original_tantivy_search(index, query, top_k, database)

    monkeypatch.setattr(Database, "get_database_version", track_version)
    monkeypatch.setattr(TantivyIndex, "search", track_tantivy_search)

    results = rag.search_dataset(dataset_path, 1)

    assert [result.question_id for result in results] == [
        "beta-id", "alpha-id", "beta-again"
    ]
    assert [result.question for result in results] == [
        "beta", "alpha", "beta"
    ]
    assert version_calls == 1
    if embedding:
        assert embedder.queries == ["beta", "alpha"]
        assert tantivy_calls == 0
    else:
        assert tantivy_calls == 2
        assert [Path(result.retrieved_sources[0].file_path).name
                for result in results] == [
            "beta.txt", "alpha.txt", "beta.txt"
        ]


def test_search_result_json_records_requested_k(tmp_path: Path) -> None:
    """Dataset JSON output stores the caller's requested result size."""
    output_path = tmp_path / "results" / "dataset_answer.json"
    results = [MinimalSearchResults(
        question_id="question-id",
        question="question",
        retrieved_sources=[],
    )]

    create_json_file(output_path, results, 4)

    output = json.loads(output_path.read_text(encoding="utf-8"))
    assert output["k"] == 4
    assert output["search_results"][0]["question_id"] == "question-id"
