from dataclasses import dataclass
from .Chunker.FileChunker.MarkDownChunker import MarkDownChunker
from .Chunker.FileChunker.PythonChunker import PythonChunker
from .Chunker.FileChunker.TextChunker import TextChunker
from .Chunker.RangeSplitter import DEFAULT_OVERLAP_RATIO
from .Chunker.Chunk import IdGenerator, Chunk
from DataHandler.DatabaseHandler.DataBaseHandler import DataBaseHandler
from SLM.embedding import Embedder
from tqdm import tqdm  # type: ignore[import-untyped]
from typing import List, Sequence, cast
from pathlib import Path
import time

MAX_CHUNK_SIZE = 500
EMBEDDING_SAMPLE_SIZE = 224
EMBEDDING_BATCH_SIZE = 384


@dataclass
class _PendingFile:
    """Hold one file until all its segment vectors are ready."""

    path: Path
    chunks: list[Chunk]
    vectors_by_chunk: list[dict[int, Sequence[float]]]
    remaining_samples: int
    replace_chunks: bool


class Indexor:
    """
    Indexor Class Definition

    The Indexor is one of the main core element of this RAG.

    It will gather all the supported files starting from a given root folder
        and Chunks them accordingly to the max chunk size given
        by the user. If no chunk size has been define it will
        be set at MAX_CHUNK_SIZE by default.

    After the chunk phase, all of the chunk will get ranked using
        the BM25 Algorithm and the Indexor will store all of the data
        using reverse key into "project/data/processed"
    """

    SUPPORTED_EXTENSION: set[str] = {".py", ".md", ".txt"}

    def __init__(
            self,
            database: DataBaseHandler,
            embedder: Embedder | None = None,
            chunk_size: int = MAX_CHUNK_SIZE,
            overlap_ratio: float = DEFAULT_OVERLAP_RATIO) -> None:
        """Create an indexer with database and embedding dependencies.

        Args:
            database: Database used to check and persist indexed files.
            embedder: Optional model wrapper for document vectors.
            chunk_size: Maximum chunk size in source characters.
            overlap_ratio: Fraction shared between Markdown and text chunks.
        """
        self.__database = database
        self.__embedder = embedder
        self.__id_generator = IdGenerator()
        self.start = time.perf_counter()
        self.__chunker = {
            ".py": PythonChunker(chunk_size, self.__id_generator),
            ".md": MarkDownChunker(
                chunk_size, self.__id_generator, overlap_ratio
            ),
            ".txt": TextChunker(
                chunk_size, self.__id_generator, overlap_ratio
            ),
        }

    def generate_chunks(
            self, root_file: Path, include_existing: bool = True
            ) -> List[Chunk]:
        """
        Main function for Indexing files into chunks.
        This function will start to chunkenize every supported file
            into chunks containing the appropriate metadata,
            and return a chunk list of the corresponding root file.

        Parameter:
            root_file: the directory where the Indexer will gather the files.

        Return:
            include_existing: Whether to load unchanged chunks into the
                returned list. Disable this for database-native indexing.

            This function will return a list of chunks
        """
        fresh_chunks: dict[tuple[str, int], Chunk] = {}
        pending_files: dict[Path, _PendingFile] = {}
        batch_texts: list[str] = []
        batch_owners: list[tuple[Path, int, int]] = []

        for path in root_file.rglob("*"):
            if path.is_file() and path.suffix in self.SUPPORTED_EXTENSION:
                self.__index_file(
                    root_file,
                    path,
                    include_existing,
                    fresh_chunks,
                    pending_files,
                    batch_texts,
                    batch_owners,
                )

        if batch_texts:
            self.__embed_batch(batch_texts, batch_owners, pending_files)
            self.__store_ready_files(pending_files)
        if pending_files:
            raise RuntimeError("Some file embeddings were not completed")

        if not include_existing:
            return []
        chunks_by_key = {
            (chunk.file_path_hash, chunk.id): chunk
            for chunk in self.__database.get_all_chunks()
        }
        chunks_by_key.update(fresh_chunks)
        return list(chunks_by_key.values())

    def __index_file(
            self,
            root: Path,
            path: Path,
            include_existing: bool,
            fresh_chunks: dict[tuple[str, int], Chunk],
            pending_files: dict[Path, _PendingFile],
            batch_texts: list[str],
            batch_owners: list[tuple[Path, int, int]],
            ) -> None:
        """Chunk a changed file and queue its text samples for embedding."""
        print(f"processing: {path}")
        modified = self.__database.check_file_modified(path)
        metadata = self.__database.get_file_metadata(path)
        if not modified:
            self.__update_timestamp(path, metadata)
            if self.__embedder is None or (
                    self.__database.file_has_complete_embeddings(path)):
                return
            chunks = self.__database.get_file_chunks(path)
            replace_chunks = False
        else:
            path_hash, content_hash = self.__database.get_file_identity(path)
            self.__id_generator.reset()
            chunks = self.__chunker[path.suffix].chunk(path)
            self.__set_chunk_identity(
                path_hash, content_hash, chunks, include_existing,
                fresh_chunks
            )
            if self.__embedder is None:
                self.__database.update_file_metadata(path)
                self.__database.replace_file_chunks(path, chunks)
                return
            replace_chunks = True

        pending_file, samples = self.__prepare_file(
            root, path, chunks, replace_chunks
        )
        pending_files[path] = pending_file
        self.__queue_samples(
            samples,
            pending_files,
            batch_texts,
            batch_owners,
        )
        self.__store_ready_files(pending_files)

    def __set_chunk_identity(
            self,
            path_hash: str,
            content_hash: str,
            chunks: list[Chunk],
            include_existing: bool,
            fresh_chunks: dict[tuple[str, int], Chunk],
            ) -> None:
        """Attach stable file identity to new chunks."""
        for chunk in tqdm(
            iter(chunks), total=len(chunks),
            bar_format="{n_fmt}/{total_fmt} | {l_bar}{bar}",
            leave=False,
            desc="Creating new chunks for Database",
        ):
            chunk.file_path_hash = path_hash
            chunk.file_content_hash = content_hash
            if include_existing:
                fresh_chunks[(path_hash, chunk.id)] = chunk

    def __prepare_file(
            self,
            root: Path,
            path: Path,
            chunks: list[Chunk],
            replace_chunks: bool,
            ) -> tuple[_PendingFile, list[tuple[str, tuple[Path, int, int]]]]:
        """Format samples and record which parent chunk owns each one."""
        source = path.read_text(encoding="utf-8")
        try:
            file_label = path.resolve().relative_to(
                Path.cwd().resolve()
            ).as_posix()
        except ValueError:
            file_label = path.relative_to(root).as_posix()

        samples: list[tuple[str, tuple[Path, int, int]]] = []
        vectors_by_chunk: list[dict[int, Sequence[float]]] = []
        for chunk_index, chunk in enumerate(chunks):
            chunk_text = source[chunk.start:chunk.end]
            text_samples = self.__split_text(chunk_text)
            vectors_by_chunk.append({})
            samples.extend(
                (
                    f"file: {file_label} chunk: {chunk.chunk_type.value} "
                    f"text: {sample}",
                    (path, chunk_index, segment_index),
                )
                for segment_index, sample in enumerate(text_samples)
            )
        pending_file = _PendingFile(
            path=path,
            chunks=chunks,
            vectors_by_chunk=vectors_by_chunk,
            remaining_samples=len(samples),
            replace_chunks=replace_chunks,
        )
        return pending_file, samples

    def __queue_samples(
            self,
            samples: list[tuple[str, tuple[Path, int, int]]],
            pending_files: dict[Path, _PendingFile],
            batch_texts: list[str],
            batch_owners: list[tuple[Path, int, int]],
            ) -> None:
        """Fill batches across files and save files when vectors are ready."""
        for text, owner in samples:
            batch_texts.append(text)
            batch_owners.append(owner)
            if len(batch_texts) == EMBEDDING_BATCH_SIZE:
                self.__embed_batch(batch_texts, batch_owners, pending_files)
                self.__store_ready_files(pending_files)
                batch_texts.clear()
                batch_owners.clear()

    def __embed_batch(
            self,
            texts: list[str],
            owners: list[tuple[Path, int, int]],
            pending_files: dict[Path, _PendingFile],
            ) -> None:
        """Embed one full batch and route vectors to their parent chunks."""
        if self.__embedder is None:
            raise RuntimeError("An embedder is required for vector batches")
        vectors = cast(
            Sequence[Sequence[float]],
            self.__embedder.embed_documents(texts),
        )
        if len(vectors) != len(owners):
            raise ValueError("Every text sample must have one embedding")
        for owner, vector in zip(owners, vectors):
            path, chunk_index, segment_index = owner
            pending_file = pending_files[path]
            pending_file.vectors_by_chunk[chunk_index][segment_index] = vector
            pending_file.remaining_samples -= 1

    def __store_ready_files(
            self, pending_files: dict[Path, _PendingFile]) -> None:
        """Persist files once all their segment vectors are available."""
        ready_paths = [
            path for path, pending_file in pending_files.items()
            if pending_file.remaining_samples == 0
        ]
        for path in ready_paths:
            pending_file = pending_files[path]
            grouped_vectors = [
                [segments[index] for index in sorted(segments)]
                for segments in pending_file.vectors_by_chunk
            ]
            if pending_file.replace_chunks:
                self.__database.update_file_metadata(path)
                self.__database.replace_file_chunks(
                    path, pending_file.chunks, grouped_vectors
                )
            else:
                self.__database.replace_file_embeddings(
                    path, pending_file.chunks, grouped_vectors
                )
            del pending_files[path]

    def __update_timestamp(
            self, path: Path, metadata: dict[str, object] | None) -> None:
        """Refresh metadata when an unchanged file's timestamp changed."""
        if metadata is not None and path.stat().st_mtime != metadata[
                "modified_timestamp"]:
            self.__database.update_file_metadata(path)

    def __split_text(self, text: str) -> list[str]:
        """Split source text into bounded character windows."""
        if not text:
            return [""]
        return [
            text[start:start + EMBEDDING_SAMPLE_SIZE]
            for start in range(0, len(text), EMBEDDING_SAMPLE_SIZE)
        ]
