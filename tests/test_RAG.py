from pathlib import Path
import json
import sqlite3
from typing import List

import pytest
import sqlite_vec

from src.RAG import RAG, RagError
from Algorithm.Match import ChunkKey, DatabaseBM25Index
from src.SLM.embedding import Embedder


def test_default_mode_indexes_and_searches_with_bm25(
        tmp_path: Path, embedder: Embedder) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "sample.md"
    source.write_text("# title\nsearchable text\n", encoding="utf-8")

    rag = RAG(tmp_path / "index.db", corpus, embedder=embedder)
    rag.index()
    results = rag.search("searchable", 1)

    assert len(results) == 1
    assert getattr(embedder, "texts") == []
    assert getattr(embedder, "queries") == []
    assert results[0].file_path == str(source.resolve())
    assert results[0].first_character_index == 0
    assert results[0].last_character_index == len(
        source.read_text(encoding="utf-8")
    )


def test_search_normalizes_user_query(
        tmp_path: Path, embedder: Embedder) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "sample.md"
    source.write_text("# title\nSearchable_Value text\n", encoding="utf-8")

    rag = RAG(tmp_path / "index.db", corpus, embedder=embedder)
    rag.index()
    results = rag.search("SEARCHABLE-VALUE!", 1)

    assert len(results) == 1
    assert results[0].file_path == str(source.resolve())


def test_search_dataset_batches_uncached_bm25_questions(
        tmp_path: Path,
        embedder: Embedder,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """Dataset retrieval should pass all cache misses to one BM25 batch."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    first_source = corpus / "first.md"
    second_source = corpus / "second.md"
    first_source.write_text("shared alpha", encoding="utf-8")
    second_source.write_text("shared beta", encoding="utf-8")
    dataset_path = tmp_path / "questions.json"
    dataset_path.write_text(json.dumps({
        "rag_questions": [
            {"question_id": "one", "question": "shared alpha"},
            {"question_id": "two", "question": "shared beta"},
        ],
    }), encoding="utf-8")

    calls: list[list[list[str]]] = []
    original_search_many = DatabaseBM25Index.search_many

    def track_search_many(
            matcher: DatabaseBM25Index,
            queries: List[List[str]],
            top_k: int = 10,
            ) -> List[List[tuple[ChunkKey, float]]]:
        calls.append(queries)
        return original_search_many(matcher, queries, top_k)

    monkeypatch.setattr(
        DatabaseBM25Index, "search_many", track_search_many
    )
    rag = RAG(
        tmp_path / "index.db",
        corpus,
        cache_directory=tmp_path / "cache",
        embedder=embedder,
    )
    rag.index()

    results = rag.search_dataset(dataset_path, 1)

    assert len(calls) == 1
    assert len(calls[0]) == 2
    assert [result.question_id for result in results] == ["one", "two"]
    assert results[0].retrieved_sources[0].file_path == str(
        first_source.resolve()
    )
    assert results[1].retrieved_sources[0].file_path == str(
        second_source.resolve()
    )


def test_search_returns_project_relative_corpus_paths(
        tmp_path: Path,
        embedder: Embedder,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    monkeypatch.chdir(tmp_path)
    corpus = tmp_path / "data/raw/vllm-0.10.1"
    corpus.mkdir(parents=True)
    source = corpus / "sample.md"
    source.write_text("# title\nsearchable text\n", encoding="utf-8")

    rag = RAG(tmp_path / "index.db", corpus, embedder=embedder)
    rag.index()
    results = rag.search("searchable", 1)

    assert len(results) == 1
    assert results[0].file_path == "data/raw/vllm-0.10.1/sample.md"


def test_embedding_mode_indexes_and_searches_vectors(
        tmp_path: Path, embedder: Embedder) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "sample.md"
    source.write_text("# title\nsearchable text\n", encoding="utf-8")

    rag = RAG(
        tmp_path / "index.db",
        corpus,
        embedder=embedder,
        embedding=True,
    )
    rag.index()
    results = rag.search("searchable", 1)

    assert len(results) == 1
    assert getattr(embedder, "queries") == ["searchable"]


def test_embedding_search_rejects_bm25_only_database(
        tmp_path: Path, embedder: Embedder) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.md").write_text(
        "# title\nsearchable text\n", encoding="utf-8"
    )
    database_path = tmp_path / "index.db"
    RAG(database_path, corpus).index()

    rag = RAG(
        database_path,
        corpus,
        embedder=embedder,
        embedding=True,
    )
    with pytest.raises(
            RagError,
            match="Only BM25 chunks, need reindexing for hybrid retrieval",
            ):
        rag.search("searchable", 1)


def test_embedding_mode_backfills_bm25_only_database(
        tmp_path: Path, embedder: Embedder) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "sample.md"
    source.write_text("# title\nsearchable text\n", encoding="utf-8")
    database_path = tmp_path / "index.db"
    RAG(database_path, corpus).index()

    rag = RAG(
        database_path,
        corpus,
        embedder=embedder,
        embedding=True,
    )
    rag.index()

    assert len(rag.search("searchable", 1)) == 1
    assert getattr(embedder, "queries") == ["searchable"]


def test_embedding_search_rejects_chunks_missing_vectors(
        tmp_path: Path, embedder: Embedder) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for file_number in range(2):
        (corpus / f"sample_{file_number}.md").write_text(
            f"# title {file_number}\nsearchable text {file_number}\n",
            encoding="utf-8",
        )
    database_path = tmp_path / "index.db"
    rag = RAG(
        database_path,
        corpus,
        embedder=embedder,
        embedding=True,
    )
    rag.index()

    connection = sqlite3.connect(database_path)
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    embedding_id = connection.execute(
        "SELECT embedding_id FROM chunk_embedding_map LIMIT 1"
    ).fetchone()[0]
    connection.execute(
        "DELETE FROM chunk_vectors WHERE rowid = ?", (embedding_id,)
    )
    connection.execute(
        "DELETE FROM chunk_embedding_map WHERE embedding_id = ?",
        (embedding_id,),
    )
    connection.commit()
    connection.close()

    with pytest.raises(
            RagError,
            match="Each chunk must have their corresponding vectors",
            ):
        rag.search("searchable", 1)
