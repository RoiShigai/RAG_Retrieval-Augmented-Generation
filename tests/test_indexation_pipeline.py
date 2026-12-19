"""Tests for the SQLite, SQLite-Vec, and Tantivy indexing pipeline."""

from pathlib import Path
import importlib
from typing import Iterable, Sequence

import tantivy
import pytest

from src.Database.Database import Database, PendingFile
from src.Indexor.Indexor import Indexor
from src.Indexor.TantivyIndex import TantivyIndex
from src.__main__ import build_argument_parser


class _FakeEmbedder:
    """Record embedding inputs and return deterministic test vectors."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> Sequence[Sequence[float]]:
        self.texts.extend(texts)
        self.batches.append(list(texts))
        return [[1.0, *([0.0] * 383)] for _ in texts]


def _document_count(index_path: Path) -> int:
    """Return the number of committed Tantivy documents."""
    index = tantivy.Index.open(str(index_path))
    return index.searcher().num_docs


def test_indexation_persists_chunks_vectors_and_tantivy_documents(
        tmp_path: Path) -> None:
    """Long chunks should persist as one chunk with short embedding samples."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = "camelCase_value " * 70
    (corpus / "guide.txt").write_text(source, encoding="utf-8")
    database_path = tmp_path / "storage" / "index.db"
    tantivy_path = tmp_path / "storage" / "tantivy"
    database = Database(database_path)
    embedder = _FakeEmbedder()

    try:
        chunks = Indexor(
            database,
            embedder,
            chunk_size=2000,
            overlap_ratio=0.0,
            tantivy_path=tantivy_path,
        ).generate_chunks(corpus)

        assert len(chunks) == 1
        assert database.database_path == database_path.resolve()
        assert database.get_chunk_count() == 1
        assert database.get_embedding_count() == len(embedder.texts)
        assert all(0 < len(text) <= 224 for text in embedder.texts)
        assert "".join(embedder.texts) == source
        assert _document_count(tantivy_path) == 1
    finally:
        database.close()


def test_indexation_skips_unchanged_files_and_replaces_changed_files(
        tmp_path: Path) -> None:
    """Reindexing should avoid repeat work and replace stale documents."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source_path = corpus / "guide.md"
    source_path.write_text("# Before\nalpha\n", encoding="utf-8")
    tantivy_path = tmp_path / "tantivy"
    database = Database(tmp_path / "index.db")
    embedder = _FakeEmbedder()
    indexor = Indexor(database, embedder, tantivy_path=tantivy_path)

    try:
        first = indexor.generate_chunks(corpus)
        embedded_count = len(embedder.texts)
        unchanged = indexor.generate_chunks(corpus, include_existing=False)

        assert first
        assert unchanged == []
        assert len(embedder.texts) == embedded_count
        assert _document_count(tantivy_path) == len(first)

        source_path.write_text("# After\nbeta\n", encoding="utf-8")
        updated = indexor.generate_chunks(corpus)

        assert updated
        assert database.get_chunk_count() == len(updated)
        assert _document_count(tantivy_path) == len(updated)

        source_path.unlink()
        indexor.generate_chunks(corpus, include_existing=False)

        assert database.get_chunk_count() == 0
        assert database.get_embedding_count() == 0
        assert _document_count(tantivy_path) == 0
    finally:
        database.close()


def test_invalid_embedding_batch_does_not_replace_persisted_file(
        tmp_path: Path) -> None:
    """An invalid vector batch should fail before replacing stored chunks."""

    class _InvalidEmbedder:
        """Return vectors with an invalid dimension."""

        def embed_documents(
                self, texts: list[str]
                ) -> Sequence[Sequence[float]]:
            return [[0.0] for _ in texts]

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source_path = corpus / "guide.txt"
    source_path.write_text("initial", encoding="utf-8")
    database = Database(tmp_path / "index.db")
    indexor = Indexor(database, tantivy_path=tmp_path / "tantivy")

    try:
        original = indexor.generate_chunks(corpus)
        source_path.write_text("changed", encoding="utf-8")
        failing_indexor = Indexor(
            database,
            _InvalidEmbedder(),
            tantivy_path=tmp_path / "tantivy",
        )

        try:
            failing_indexor.generate_chunks(corpus, include_existing=False)
        except ValueError as error:
            assert "384" in str(error)
        else:
            raise AssertionError("Expected invalid embeddings to fail")

        assert database.get_chunk_count() == len(original)
    finally:
        database.close()


def test_pending_sqlite_file_is_replayed_after_tantivy_failure(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """A Tantivy failure should leave enough state for the next run."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source_path = corpus / "guide.txt"
    source_path.write_text("recoverable", encoding="utf-8")
    database = Database(tmp_path / "index.db")
    tantivy_path = tmp_path / "tantivy"

    def fail_synchronization(
            _index: TantivyIndex, _pending: Iterable[PendingFile]
            ) -> bool:
        raise RuntimeError("simulated Tantivy failure")

    try:
        monkeypatch.setattr(
            TantivyIndex, "synchronize", fail_synchronization
        )
        try:
            Indexor(database, tantivy_path=tantivy_path).generate_chunks(
                corpus, include_existing=False
            )
        except RuntimeError as error:
            assert "simulated Tantivy" in str(error)
        else:
            raise AssertionError("Expected Tantivy synchronization to fail")

        metadata = database.get_file_metadata(source_path)
        assert metadata is not None and metadata.needs_index

        monkeypatch.undo()
        Indexor(database, tantivy_path=tantivy_path).generate_chunks(
            corpus, include_existing=False
        )

        metadata = database.get_file_metadata(source_path)
        assert metadata is not None and not metadata.needs_index
        assert _document_count(tantivy_path) == 1
    finally:
        database.close()


def test_embedding_batches_are_shared_across_files(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        ) -> None:
    """One embedding batch should accept segments from multiple files."""
    indexor_module = importlib.import_module("src.Indexor.Indexor")
    monkeypatch.setattr(indexor_module, "EMBEDDING_BATCH_SIZE", 3)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "first.txt").write_text("A" * 300, encoding="utf-8")
    (corpus / "second.txt").write_text("B" * 300, encoding="utf-8")
    database = Database(tmp_path / "index.db")
    embedder = _FakeEmbedder()

    try:
        Indexor(
            database, embedder, tantivy_path=tmp_path / "tantivy"
        ).generate_chunks(corpus, include_existing=False)

        assert [len(batch) for batch in embedder.batches] == [3, 1]
        assert "A" * 224 in embedder.batches[0]
        assert "B" * 224 in embedder.batches[0]
    finally:
        database.close()


def test_embeddings_flag_is_opt_in() -> None:
    """The CLI should default to Tantivy-only indexing."""
    parser = build_argument_parser()

    assert not parser.parse_args([]).embeddings
    assert parser.parse_args(["--embeddings"]).embeddings


def test_embedding_mode_backfills_vectors_and_bm25_mode_preserves_them(
        tmp_path: Path) -> None:
    """Embedding runs backfill missing vectors; lexical runs preserve valid."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source_path = corpus / "guide.txt"
    source_path.write_text("first version", encoding="utf-8")
    database = Database(tmp_path / "index.db")
    tantivy_path = tmp_path / "tantivy"

    try:
        Indexor(database, tantivy_path=tantivy_path).generate_chunks(
            corpus, include_existing=False
        )
        metadata = database.get_file_metadata(source_path)
        assert metadata is not None and not metadata.embeddings_indexed
        assert database.get_embedding_count() == 0

        embedder = _FakeEmbedder()
        Indexor(
            database, embedder, tantivy_path=tantivy_path
        ).generate_chunks(corpus, include_existing=False)
        assert database.get_embedding_count() == 1
        metadata = database.get_file_metadata(source_path)
        assert metadata is not None and metadata.embeddings_indexed

        Indexor(database, tantivy_path=tantivy_path).generate_chunks(
            corpus, include_existing=False
        )
        assert database.get_embedding_count() == 1

        source_path.write_text("second version", encoding="utf-8")
        Indexor(database, tantivy_path=tantivy_path).generate_chunks(
            corpus, include_existing=False
        )
        assert database.get_embedding_count() == 0

        Indexor(
            database, _FakeEmbedder(), tantivy_path=tantivy_path
        ).generate_chunks(corpus, include_existing=False)
        assert database.get_embedding_count() == 1
    finally:
        database.close()
