"""Coordinate file chunking, embeddings, SQLite, and Tantivy indexing."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from Chunker.Chunk import Chunk, IdGenerator
from Chunker.FileChunker.FileChunker import FileChunker
from Chunker.FileChunker.MarkDownChunker import MarkDownChunker
from Chunker.FileChunker.PythonChunker import PythonChunker
from Chunker.FileChunker.TextChunker import TextChunker
from Chunker.RangeSplitter import DEFAULT_OVERLAP_RATIO
from Database.Database import Database
from Indexor.Embedding import (
    DocumentEmbedder,
    EMBEDDING_DIMENSION,
)
from Indexor.TantivyIndex import TantivyIndex

EMBEDDING_SAMPLE_SIZE = 224
EMBEDDING_BATCH_SIZE = 384
SUPPORTED_EXTENSION = {".py", ".md", ".txt"}


@dataclass
class _PendingFile:
    """Keep a changed file until all its segment vectors are ready."""

    path: Path
    source: str
    content_hash: str
    modified_timestamp: float
    chunks: list[Chunk]
    chunk_ids: list[str]
    vector_groups: list[list[list[float]]] | None
    remaining_samples: int


class Indexor:
    """Index supported source files into SQLite, SQLite-Vec, and Tantivy."""

    def __init__(
            self,
            database: Database,
            embedder: DocumentEmbedder | None = None,
            chunk_size: int = 2000,
            overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
            tantivy_path: Path | None = None,
            ) -> None:
        """Prepare chunkers and storage backends for one indexing run.

        Args:
            database: SQLite database used to store index data.
            embedder: Optional document embedder for SQLite-Vec vectors.
            chunk_size: Maximum chunk size in source characters.
            overlap_ratio: Overlap for Markdown and text chunking.
            tantivy_path: Tantivy directory, defaulting beside the database.
        """
        self.__database = database
        self.__embedder = embedder
        self.__id_generator = IdGenerator()
        self.__chunkers: dict[str, FileChunker] = {
            ".py": PythonChunker(chunk_size, self.__id_generator),
            ".md": MarkDownChunker(
                chunk_size, self.__id_generator, overlap_ratio
            ),
            ".txt": TextChunker(
                chunk_size, self.__id_generator, overlap_ratio
            ),
        }
        selected_tantivy_path = tantivy_path
        if selected_tantivy_path is None:
            selected_tantivy_path = database.database_path.with_name(
                f"{database.database_path.stem}_tantivy"
            )
        self.__tantivy = TantivyIndex(selected_tantivy_path)

    def generate_chunks(
            self,
            root_file: Path,
            include_existing: bool = True,
            ) -> list[Chunk]:
        """
        Chunk and index every supported file under ``root_file``.

        Args:
            root_file: Corpus directory to scan recursively.
            include_existing: Materialize and return all stored chunks after
                indexing. Set false for database-native indexing.

        Returns:
            All persisted chunks, or an empty list when materialization is off.

        Raises:
            NotADirectoryError: If ``root_file`` is not a directory.
        """
        corpus = root_file.resolve()
        if not corpus.is_dir():
            raise NotADirectoryError(corpus)

        active_paths: set[str] = set()
        pending_files: dict[str, _PendingFile] = {}
        batch_texts: list[str] = []
        batch_owners: list[tuple[str, int]] = []
        for path in corpus.rglob("*"):
            if not path.is_file() or path.suffix not in SUPPORTED_EXTENSION:
                continue
            active_paths.add(str(path.resolve()))
            print(f"process: {path}")
            self.__queue_file(
                path, pending_files, batch_texts, batch_owners
            )

        if batch_texts:
            self.__embed_batch(batch_texts, batch_owners, pending_files)
            self.__store_ready_files(pending_files)
        if pending_files:
            raise RuntimeError("Some file embeddings were not completed")

        self.__database.mark_deleted_files(active_paths)
        if self.__tantivy.requires_rebuild:
            self.__database.mark_all_files_for_indexing()
            self.__tantivy.rebuild()
        self.__tantivy.synchronize(self.__database.iter_pending_files())
        self.__database.complete_pending_indexing()
        self.__tantivy.mark_schema_current()
        if include_existing:
            return self.__database.get_all_chunks()
        return []

    def __queue_file(
            self,
            path: Path,
            pending_files: dict[str, _PendingFile],
            batch_texts: list[str],
            batch_owners: list[tuple[str, int]],
            ) -> None:
        """Prepare one changed file and queue its text segments."""
        prepared = self.__prepare_file(path)
        if prepared is None:
            return
        pending_file, samples = prepared
        if pending_file.remaining_samples == 0:
            self.__store_file(pending_file)
            return
        pending_files[str(path.resolve())] = pending_file
        for text, owner in samples:
            batch_texts.append(text)
            batch_owners.append(owner)
            if len(batch_texts) == EMBEDDING_BATCH_SIZE:
                self.__embed_batch(batch_texts, batch_owners, pending_files)
                self.__store_ready_files(pending_files)
                batch_texts.clear()
                batch_owners.clear()

    def __prepare_file(
            self, path: Path
            ) -> tuple[
                _PendingFile, list[tuple[str, tuple[str, int]]]
            ] | None:
        """Chunk a changed file and prepare its embedding samples."""
        source = path.read_text(encoding="utf-8")
        content_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        timestamp = path.stat().st_mtime
        metadata = self.__database.get_file_metadata(path)
        if metadata is not None and metadata.content_hash == content_hash:
            if metadata.modified_timestamp != timestamp:
                self.__database.update_file_timestamp(path, timestamp)
            has_required_embeddings = (
                self.__embedder is None or metadata.embeddings_indexed
            )
            if (
                    not metadata.deleted
                    and has_required_embeddings
                    and not self.__database.file_has_empty_chunks(path)
            ):
                return None

        self.__id_generator.reset()
        chunks = [
            chunk for chunk in self.__chunkers[path.suffix].chunk(path)
            if chunk.end > chunk.start
        ]
        path_hash = hashlib.sha256(
            str(path.resolve()).encode("utf-8")
        ).hexdigest()
        for chunk in chunks:
            chunk.file_path_hash = path_hash
            chunk.file_content_hash = content_hash
        chunk_ids = [
            hashlib.sha256(
                f"{path.resolve()}\0{chunk.id}".encode("utf-8")
            ).hexdigest()
            for chunk in chunks
        ]
        samples = self.__embedding_samples(path, chunks, source)
        vector_groups: list[list[list[float]]] | None = None
        if self.__embedder is not None:
            vector_groups = [[] for _ in chunks]
        pending_file = _PendingFile(
            path=path,
            source=source,
            content_hash=content_hash,
            modified_timestamp=timestamp,
            chunks=chunks,
            chunk_ids=chunk_ids,
            vector_groups=vector_groups,
            remaining_samples=len(samples),
        )
        return pending_file, samples

    def __embedding_samples(
            self, path: Path, chunks: Sequence[Chunk], source: str
            ) -> list[tuple[str, tuple[str, int]]]:
        """Split source ranges into 224-character model inputs."""
        if self.__embedder is None:
            return []
        file_key = str(path.resolve())
        samples: list[tuple[str, tuple[str, int]]] = []
        for chunk_index, chunk in enumerate(chunks):
            content = source[chunk.start:chunk.end]
            for start in range(0, len(content), EMBEDDING_SAMPLE_SIZE):
                samples.append((
                    content[start:start + EMBEDDING_SAMPLE_SIZE],
                    (file_key, chunk_index),
                ))
        return samples

    def __embed_batch(
            self,
            texts: Sequence[str],
            owners: Sequence[tuple[str, int]],
            pending_files: dict[str, _PendingFile],
            ) -> None:
        """Embed a shared batch and route vectors to their source chunks."""
        if self.__embedder is None:
            raise RuntimeError("An embedder is required for vector batches")
        vectors = self.__embedder.embed_documents(list(texts))
        self.__validate_vectors(texts, vectors)
        for (file_key, chunk_index), vector in zip(
                owners, vectors, strict=True):
            pending_file = pending_files[file_key]
            if pending_file.vector_groups is None:
                raise RuntimeError("Embedding groups were not initialized")
            pending_file.vector_groups[chunk_index].append(
                [float(value) for value in vector]
            )
            pending_file.remaining_samples -= 1

    def __store_ready_files(
            self, pending_files: dict[str, _PendingFile]
            ) -> None:
        """Persist files after all their embedding batches finish."""
        ready_paths = [
            path for path, pending in pending_files.items()
            if pending.remaining_samples == 0
        ]
        for path in ready_paths:
            self.__store_file(pending_files.pop(path))

    def __store_file(self, pending_file: _PendingFile) -> None:
        """Replace SQLite records for one fully prepared file."""
        self.__database.replace_file(
            pending_file.path,
            pending_file.content_hash,
            pending_file.modified_timestamp,
            pending_file.source,
            pending_file.chunks,
            pending_file.chunk_ids,
            pending_file.vector_groups,
        )

    @staticmethod
    def __validate_vectors(
            texts: Sequence[str], vectors: Sequence[Sequence[float]]
            ) -> None:
        """Reject incomplete or wrongly sized embedding batches."""
        if len(texts) != len(vectors):
            raise ValueError("Every embedding sample must have one vector")
        if any(len(vector) != EMBEDDING_DIMENSION for vector in vectors):
            raise ValueError(
                f"Embeddings must have {EMBEDDING_DIMENSION} values"
            )
