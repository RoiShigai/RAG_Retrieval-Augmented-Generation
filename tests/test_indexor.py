import os
import importlib
import sqlite3
from pathlib import Path

import pytest

from src.Algorithm.Match import BM25Index
from src.DataHandler.DatabaseHandler.DataBaseHandler import DataBaseHandler
from src.Indexor.Indexor import EMBEDDING_SAMPLE_SIZE, Indexor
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


def test_repeated_text_terms_keep_frequency_in_database(
        tmp_path: Path) -> None:
    database = DataBaseHandler(tmp_path / "index.db")
    source = tmp_path / "repeated.txt"
    source.write_text("cache cache cache", encoding="utf-8")

    Indexor(database).generate_chunks(tmp_path)
    database.refresh_bm25_metadata()
    postings, _chunk_count, _token_length = database.get_bm25_postings(
        ["cache"]
    )

    assert len(postings) == 1
    assert postings[0][3] == 3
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
    expected_segments = [
        (0, segment_index)
        for segment_index in range(
            (len(source.read_text(encoding="utf-8"))
             + EMBEDDING_SAMPLE_SIZE - 1) // EMBEDDING_SAMPLE_SIZE
        )
    ]
    assert segments == expected_segments
    connection.close()
    database.close()


def test_embedding_batches_are_filled_across_files(
        tmp_path: Path,
        embedder: Embedder,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    indexor_module = importlib.import_module("src.Indexor.Indexor")
    monkeypatch.setattr(indexor_module, "EMBEDDING_BATCH_SIZE", 16)
    database_path = tmp_path / "index.db"
    database = DataBaseHandler(database_path)
    for file_number in range(3):
        source = tmp_path / f"file_{file_number}.txt"
        source.write_text("word " * 400, encoding="utf-8")

    Indexor(database, embedder, chunk_size=2000).generate_chunks(tmp_path)

    batches = getattr(embedder, "batches")
    sample_count = (
        2000 + EMBEDDING_SAMPLE_SIZE - 1
    ) // EMBEDDING_SAMPLE_SIZE
    total_samples = sample_count * 3
    assert [len(batch) for batch in batches] == [16, total_samples - 16]
    assert any(
        len({
            file_number
            for file_number in range(3)
            if f"file_{file_number}.txt" in " ".join(batch)
        }) > 1
        for batch in batches
    )
    connection = sqlite3.connect(database_path)
    vectors_per_file = connection.execute(
        "SELECT f.path, COUNT(m.embedding_id) "
        "FROM chunk_embedding_map m "
        "JOIN files f ON f.hash_id = m.hash_id "
        "GROUP BY f.path ORDER BY f.path"
    ).fetchall()
    assert [count for _path, count in vectors_per_file] == [
        sample_count, sample_count, sample_count
    ]
    connection.close()
    database.close()


def test_indexor_passes_overlap_ratio_to_text_chunkers(
        tmp_path: Path) -> None:
    database = DataBaseHandler(tmp_path / "index.db")
    content = "word " * 80
    markdown_path = tmp_path / "overlap.md"
    text_path = tmp_path / "overlap.txt"
    markdown_path.write_text(content, encoding="utf-8")
    text_path.write_text(content, encoding="utf-8")

    chunks = Indexor(
        database, chunk_size=40, overlap_ratio=0.15
    ).generate_chunks(tmp_path)

    for path in (markdown_path, text_path):
        file_chunks = sorted(
            (chunk for chunk in chunks if chunk.file_path == path),
            key=lambda chunk: chunk.start,
        )
        assert any(
            current.start < previous.end
            for previous, current in zip(file_chunks, file_chunks[1:])
        )
    database.close()
