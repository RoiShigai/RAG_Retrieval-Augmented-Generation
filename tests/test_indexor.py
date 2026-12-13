import os
import sqlite3
from pathlib import Path

from src.Algorithm.Match import BM25Index
from src.DataHandler.DatabaseHandler.DataBaseHandler import DataBaseHandler
from src.Indexor.Indexor import Indexor
from src.Indexor.Chunker.Chunk import ChunkType
from src.SLM.embedding import Embedder


def test_reindex_keeps_tokens_for_unchanged_files(
        tmp_path: Path, embedder: Embedder) -> None:
    database = DataBaseHandler(tmp_path / "index.db")
    first_file = tmp_path / "first.py"
    second_file = tmp_path / "second.py"
    first_file.write_text("def first():\n    return alpha\n")
    second_file.write_text("def second():\n    return beta\n")

    indexor = Indexor(database, embedder)
    initial_chunks = indexor.generate_chunks(tmp_path)
    database.store_bm25_index(BM25Index().create_index(initial_chunks))
    original_timestamp = second_file.stat().st_mtime

    first_file.write_text("def first():\n    return gamma\n")
    os.utime(first_file, (original_timestamp + 10, original_timestamp + 10))

    updated_chunks = Indexor(database, embedder).generate_chunks(tmp_path)
    tokens_by_file = {
        chunk.file_path.name: chunk.tokens
        for chunk in updated_chunks
    }

    assert any("gamma" in tokens for tokens in tokens_by_file.values())
    assert any("beta" in tokens for tokens in tokens_by_file.values())
    database.close()


def test_generated_tokens_are_persisted_for_bm25_rebuild(
        tmp_path: Path, embedder: Embedder) -> None:
    database = DataBaseHandler(tmp_path / "index.db")
    source = tmp_path / "sample.py"
    source.write_text("def sample():\n    return searchable\n")

    Indexor(database, embedder).generate_chunks(tmp_path)
    persisted_chunks = database.get_all_chunks()
    rebuilt_index = BM25Index()
    rebuilt_index.create_index(persisted_chunks)

    assert persisted_chunks
    assert any("searchable" in chunk.tokens for chunk in persisted_chunks)
    assert "searchable" in rebuilt_index.inverted_index
    database.close()


def test_indexing_mode_does_not_load_existing_chunks(
        tmp_path: Path, embedder: Embedder) -> None:
    database = DataBaseHandler(tmp_path / "index.db")
    source = tmp_path / "sample.py"
    source.write_text("def sample():\n    return searchable\n")

    chunks = Indexor(database, embedder).generate_chunks(
        tmp_path, include_existing=False
    )

    assert chunks == []
    assert database.get_all_chunks()
    database.close()


def test_indexor_chunks_and_persists_text_files(
        tmp_path: Path, embedder: Embedder) -> None:
    database = DataBaseHandler(tmp_path / "index.db")
    source = tmp_path / "guide.txt"
    source.write_text("A searchable text paragraph.\n\nAnother paragraph.")

    chunks = Indexor(database, embedder).generate_chunks(tmp_path)
    stored_chunks = database.get_all_chunks()

    assert chunks
    assert all(
        chunk.chunk_type.value == ChunkType.TEXT_SECTION.value
        for chunk in chunks
    )
    assert any("searchable" in chunk.tokens for chunk in chunks)
    assert any(chunk.chunk_type.value == ChunkType.TEXT_SECTION.value
               for chunk in stored_chunks)
    assert any(
        source.read_text() in text
        for text in embedder.texts
    )
    database.close()


def test_long_parent_chunk_stores_multiple_segment_vectors(
        tmp_path: Path, embedder: Embedder) -> None:
    database_path = tmp_path / "index.db"
    database = DataBaseHandler(database_path)
    source = tmp_path / "long.txt"
    source.write_text("alpha beta " * 40, encoding="utf-8")

    Indexor(database, embedder, chunk_size=1000).generate_chunks(tmp_path)

    connection = sqlite3.connect(database_path)
    segments = connection.execute(
        "SELECT chunk_id, segment_index FROM chunk_embedding_map "
        "ORDER BY segment_index"
    ).fetchall()
    assert segments == [(0, 0), (0, 1), (0, 2)]
    connection.close()
    database.close()
