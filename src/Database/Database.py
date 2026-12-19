"""SQLite storage for indexed chunks and their embedding vectors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sqlite3
from typing import Iterable, Sequence

import sqlite_vec

from Chunker.Chunk import Chunk, ChunkType

EMBEDDING_DIMENSION = 384
SQLITE_VEC_MAX_K = 4096


@dataclass(frozen=True)
class FileMetadata:
    """Store the indexing state for one source file.

    Args:
        content_hash: SHA-256 digest of the latest source contents.
        modified_timestamp: Last observed source-file modification time.
        needs_index: Whether the Tantivy index still needs this file.
        deleted: Whether this file was removed from the corpus.
        embeddings_indexed: Whether this file has completed vector indexing.
    """

    content_hash: str
    modified_timestamp: float
    needs_index: bool
    deleted: bool
    embeddings_indexed: bool


@dataclass(frozen=True)
class IndexedChunk:
    """Represent a chunk as persisted for Tantivy synchronization.

    Args:
        chunk_id: Stable database and Tantivy identifier.
        file_path: Absolute path of the source file.
        file_type: Source extension without its leading dot.
        chunk_type: Semantic chunk kind.
        chunk_number: Chunk sequence number within its file.
        start: Inclusive source offset.
        end: Exclusive source offset.
        parent_id: Parent chunk sequence number, if present.
        search_text: Normalized source and context terms from the chunker.
        content: Original source text covered by the chunk.
    """

    chunk_id: str
    file_path: str
    file_type: str
    chunk_type: str
    chunk_number: int
    start: int
    end: int
    parent_id: int | None
    search_text: str
    content: str


@dataclass(frozen=True)
class ChunkSourceRange:
    """Store the minimal source data needed for search results.

    Args:
        chunk_id: Stable chunk identifier.
        file_path: Absolute path of the source file.
        start: Inclusive source offset.
        end: Exclusive source offset.
    """

    chunk_id: str
    file_path: str
    start: int
    end: int


@dataclass(frozen=True)
class PendingFile:
    """Hold a file whose Tantivy records need synchronization.

    Args:
        file_path: Absolute path of the source file.
        deleted: Whether this file should be removed from Tantivy.
        chunks: Current chunk records for this file.
    """

    file_path: str
    deleted: bool
    chunks: tuple[IndexedChunk, ...]


class Database:
    """Persist chunks, vectors, and index synchronization state."""

    def __init__(self, database: Path) -> None:
        """Open a SQLite database and prepare its schema.

        Args:
            database: Database file path.
        """
        self.__database_path = database.resolve()
        self.__database_path.parent.mkdir(parents=True, exist_ok=True)
        self.__db = sqlite3.connect(str(self.__database_path))
        self.__db.execute("PRAGMA foreign_keys = ON")
        self.__db.execute("PRAGMA journal_mode = WAL")
        self.__bm25_corpus_stats: tuple[int, int] | None = None
        self.__load_vector_extension()
        self.__create_tables()

    @property
    def database_path(self) -> Path:
        """Return the resolved database file path."""
        return self.__database_path

    def get_file_metadata(self, file_path: Path) -> FileMetadata | None:
        """Return persisted indexing state for a file, if it exists.

        Args:
            file_path: Source file to look up.

        Returns:
            Stored file state, or ``None`` when the file is new.
        """
        row = self.__db.execute(
            "SELECT content_hash, modified_timestamp, needs_index, deleted, "
            "embeddings_indexed "
            "FROM files WHERE file_path = ?",
            (str(file_path.resolve()),),
        ).fetchone()
        if row is None:
            return None
        return FileMetadata(
            row[0], row[1], bool(row[2]), bool(row[3]), bool(row[4])
        )

    def update_file_timestamp(self, file_path: Path, timestamp: float) -> None:
        """Update a file timestamp without reindexing unchanged contents.

        Args:
            file_path: Source file whose timestamp changed.
            timestamp: Current source-file modification time.

        Returns:
            None.
        """
        self.__db.execute(
            "UPDATE files SET modified_timestamp = ?, deleted = 0 "
            "WHERE file_path = ?",
            (timestamp, str(file_path.resolve())),
        )
        self.__db.commit()

    def replace_file(
            self,
            file_path: Path,
            content_hash: str,
            modified_timestamp: float,
            source: str,
            chunks: Sequence[Chunk],
            chunk_ids: Sequence[str],
            embeddings: Sequence[Sequence[Sequence[float]]] | None,
            ) -> None:
        """Replace a file's chunks and vectors in one SQLite transaction.

        Args:
            file_path: Indexed source file.
            content_hash: SHA-256 digest of the current file contents.
            modified_timestamp: Current source-file modification time.
            source: Complete source contents used by chunk offsets.
            chunks: Chunks produced by the configured chunker.
            chunk_ids: Stable identifiers corresponding to ``chunks``.
            embeddings: Per-chunk vectors, grouped by source segment.

        Raises:
            ValueError: If chunk, ID, vector group, or vector dimensions
                differ.

        Returns:
            ``None``.
        """
        vector_groups = self.__validate_file_data(
            chunks, chunk_ids, embeddings
        )
        resolved_path = str(file_path.resolve())
        with self.__db:
            self.__delete_file_vectors(resolved_path)
            self.__db.execute(
                "INSERT INTO files(file_path, content_hash, "
                "modified_timestamp, needs_index, deleted, "
                "embeddings_indexed) VALUES (?, ?, ?, 1, 0, ?) "
                "ON CONFLICT(file_path) DO UPDATE SET "
                "content_hash = excluded.content_hash, "
                "modified_timestamp = excluded.modified_timestamp, "
                "needs_index = 1, deleted = 0, "
                "embeddings_indexed = excluded.embeddings_indexed",
                (
                    resolved_path,
                    content_hash,
                    modified_timestamp,
                    int(embeddings is not None),
                ),
            )
            self.__db.execute(
                "DELETE FROM chunks WHERE file_path = ?", (resolved_path,)
            )
            for position, chunk in enumerate(chunks):
                self.__insert_chunk(
                    resolved_path,
                    Path(resolved_path).suffix.lstrip("."),
                    source,
                    chunk,
                    chunk_ids[position],
                    " ".join(chunk.tokens),
                )
                if vector_groups is not None:
                    self.__insert_vectors(
                        chunk_ids[position], vector_groups[position]
                    )
            self.__increment_revision()

    def mark_deleted_files(self, active_paths: set[str]) -> None:
        """Mark stored files absent from the current corpus as deleted.

        Args:
            active_paths: Resolved paths found during this indexing run.

        Returns:
            ``None``.
        """
        stored_paths = self.__db.execute(
            "SELECT file_path FROM files WHERE deleted = 0"
        ).fetchall()
        missing_paths = [
            (row[0],) for row in stored_paths if row[0] not in active_paths
        ]
        with self.__db:
            self.__db.executemany(
                "UPDATE files SET needs_index = 1, deleted = 1 "
                "WHERE file_path = ?",
                missing_paths,
            )
            if missing_paths:
                self.__increment_revision()

    def mark_all_files_for_indexing(self) -> None:
        """Mark every active file for a full Tantivy index rebuild."""
        unchanged_count = self.__db.execute(
            "SELECT COUNT(*) FROM files "
            "WHERE deleted = 0 AND needs_index = 0"
        ).fetchone()
        with self.__db:
            self.__db.execute(
                "UPDATE files SET needs_index = 1 WHERE deleted = 0"
            )
            if unchanged_count is not None and unchanged_count[0] > 0:
                self.__increment_revision()

    def iter_pending_files(self) -> Iterable[PendingFile]:
        """Yield files whose changes have not reached Tantivy yet.

        Returns:
            Pending files and their current persisted chunk records.
        """
        rows = self.__db.execute(
            "SELECT f.file_path, f.deleted, c.chunk_id, c.file_type, "
            "c.chunk_type, c.chunk_number, c.start_offset, c.end_offset, "
            "c.parent_id, c.search_text, c.raw_content FROM files f "
            "LEFT JOIN chunks c ON c.file_path = f.file_path "
            "WHERE f.needs_index = 1 "
            "ORDER BY f.file_path, c.chunk_number"
        )
        current_path: str | None = None
        current_deleted = False
        current_chunks: list[IndexedChunk] = []
        for row in rows:
            if current_path is not None and row[0] != current_path:
                yield PendingFile(
                    current_path, current_deleted, tuple(current_chunks)
                )
                current_chunks = []
            if row[0] != current_path:
                current_path = row[0]
                current_deleted = bool(row[1])
            if row[2] is not None:
                current_chunks.append(IndexedChunk(
                    chunk_id=row[2],
                    file_path=row[0],
                    file_type=row[3],
                    chunk_type=row[4],
                    chunk_number=row[5],
                    start=row[6],
                    end=row[7],
                    parent_id=row[8],
                    search_text=row[9],
                    content=row[10],
                ))
        if current_path is not None:
            yield PendingFile(
                current_path, current_deleted, tuple(current_chunks)
            )

    def complete_pending_indexing(self) -> None:
        """Clear completed Tantivy work and remove deleted file records.

        Returns:
            None.
        """
        deleted_ids = self.__db.execute(
            "SELECT m.embedding_id FROM chunk_embedding_map m "
            "JOIN chunks c ON c.chunk_id = m.chunk_id "
            "JOIN files f ON f.file_path = c.file_path WHERE f.deleted = 1"
        ).fetchall()
        pending_row = self.__db.execute(
            "SELECT COUNT(*) FROM files WHERE needs_index = 1"
        ).fetchone()
        with self.__db:
            self.__db.executemany(
                "DELETE FROM chunk_vectors WHERE rowid = ?", deleted_ids
            )
            self.__db.execute("DELETE FROM files WHERE deleted = 1")
            self.__db.execute(
                "UPDATE files SET needs_index = 0 WHERE needs_index = 1"
            )
            if pending_row is not None and pending_row[0] > 0:
                self.__increment_revision()

    def get_all_chunks(self) -> list[Chunk]:
        """Return chunk metadata for all persisted source files.

        Returns:
            Stored chunks in file and chunk order.
        """
        rows = self.__db.execute(
            "SELECT c.chunk_number, c.file_path, c.start_offset, "
            "c.end_offset, c.chunk_type, c.parent_id "
            "FROM chunks c JOIN files f ON f.file_path = c.file_path "
            "WHERE f.deleted = 0 ORDER BY c.file_path, c.chunk_number"
        ).fetchall()
        return [
            Chunk(
                id=row[0],
                file_path=Path(row[1]),
                start=row[2],
                end=row[3],
                chunk_type=ChunkType(row[4]),
                parent_id=row[5],
                tokens=[],
            )
            for row in rows
        ]

    def get_chunk_count(self) -> int:
        """Return the number of persisted chunks.

        Returns:
            Number of chunk rows in the database.
        """
        row = self.__db.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return 0 if row is None else int(row[0])

    def get_embedding_count(self) -> int:
        """Return the number of persisted segment vectors.

        Returns:
            Number of vector mappings in the database.
        """
        row = self.__db.execute(
            "SELECT COUNT(*) FROM chunk_embedding_map"
        ).fetchone()
        return 0 if row is None else int(row[0])

    def get_chunk_vector_coverage(self) -> tuple[int, int]:
        """Return non-empty chunk count and count with stored vectors.

        Returns:
            A pair containing non-empty active chunks and chunks with at
            least one corresponding vector row.
        """
        total_row = self.__db.execute(
            "SELECT COUNT(*) FROM chunks c JOIN files f "
            "ON f.file_path = c.file_path WHERE f.deleted = 0 "
            "AND c.start_offset < c.end_offset"
        ).fetchone()
        embedded_row = self.__db.execute(
            "SELECT COUNT(DISTINCT c.chunk_id) FROM chunks c "
            "JOIN files f ON f.file_path = c.file_path "
            "JOIN chunk_embedding_map m ON m.chunk_id = c.chunk_id "
            "JOIN chunk_vectors v ON v.rowid = m.embedding_id "
            "WHERE f.deleted = 0 AND c.start_offset < c.end_offset"
        ).fetchone()
        return (
            0 if total_row is None else int(total_row[0]),
            0 if embedded_row is None else int(embedded_row[0]),
        )

    def file_has_empty_chunks(self, file_path: Path) -> bool:
        """Return whether an indexed file contains an empty source range.

        Args:
            file_path: Indexed source file to inspect.

        Returns:
            ``True`` if the file has a zero-length or invalid chunk range.
        """
        row = self.__db.execute(
            "SELECT 1 FROM chunks WHERE file_path = ? "
            "AND start_offset >= end_offset LIMIT 1",
            (str(file_path.resolve()),),
        ).fetchone()
        return row is not None

    def search_vectors(
            self,
            embedding: Sequence[float],
            top_k: int,
            ) -> list[tuple[str, float]]:
        """Return chunks ranked by their closest stored segment vector.

        Args:
            embedding: Query vector with the indexed vector dimension.
            top_k: Maximum number of chunks to return.

        Returns:
            Chunk identifiers paired with cosine distances, ascending.

        Raises:
            ValueError: If the query vector has an invalid dimension.
        """
        if len(embedding) != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Embeddings must have {EMBEDDING_DIMENSION} values"
            )
        if top_k <= 0:
            return []
        embedding_count = self.get_embedding_count()
        if embedding_count == 0:
            return []
        search_limit = min(embedding_count, SQLITE_VEC_MAX_K)
        rows = self.__db.execute(
            "SELECT c.chunk_id, MIN(v.distance) AS distance "
            "FROM chunk_vectors v "
            "JOIN chunk_embedding_map m ON m.embedding_id = v.rowid "
            "JOIN chunks c ON c.chunk_id = m.chunk_id "
            "JOIN files f ON f.file_path = c.file_path "
            "WHERE v.embedding MATCH ? AND k = ? AND f.deleted = 0 "
            "GROUP BY c.chunk_id ORDER BY distance LIMIT ?",
            (
                sqlite_vec.serialize_float32(list(embedding)),
                search_limit,
                top_k,
            ),
        ).fetchall()
        print("BITE")
        return [(str(row[0]), float(row[1])) for row in rows]

    def get_chunks_by_ids(
            self, chunk_ids: Sequence[str]
            ) -> list[IndexedChunk]:
        """Return active chunk records in the requested identifier order.

        Args:
            chunk_ids: Stable chunk identifiers to load.

        Returns:
            Matching active chunks in the same order as ``chunk_ids``.
        """
        if not chunk_ids:
            return []
        chunks: dict[str, IndexedChunk] = {}
        for offset in range(0, len(chunk_ids), 500):
            batch = chunk_ids[offset:offset + 500]
            placeholders = ", ".join("?" for _ in batch)
            rows = self.__db.execute(
                "SELECT c.chunk_id, c.file_path, c.file_type, c.chunk_type, "
                "c.chunk_number, c.start_offset, c.end_offset, c.parent_id, "
                "c.search_text, c.raw_content FROM chunks c "
                "JOIN files f ON f.file_path = c.file_path "
                f"WHERE f.deleted = 0 AND c.chunk_id IN ({placeholders})",
                tuple(batch),
            ).fetchall()
            chunks.update({
                str(row[0]): IndexedChunk(
                    chunk_id=row[0],
                    file_path=row[1],
                    file_type=row[2],
                    chunk_type=row[3],
                    chunk_number=row[4],
                    start=row[5],
                    end=row[6],
                    parent_id=row[7],
                    search_text=row[8],
                    content=row[9],
                )
                for row in rows
            })
        return [
            chunks[chunk_id] for chunk_id in chunk_ids if chunk_id in chunks
        ]

    def get_source_ranges_by_ids(
            self, chunk_ids: Sequence[str]
            ) -> list[ChunkSourceRange]:
        """Return source ranges for active chunks in the requested order.

        Args:
            chunk_ids: Stable chunk identifiers to load.

        Returns:
            Matching source ranges in the same order as ``chunk_ids``.
        """
        if not chunk_ids:
            return []
        ranges: dict[str, ChunkSourceRange] = {}
        for offset in range(0, len(chunk_ids), 500):
            batch = chunk_ids[offset:offset + 500]
            placeholders = ", ".join("?" for _ in batch)
            rows = self.__db.execute(
                "SELECT c.chunk_id, c.file_path, "
                "c.start_offset, c.end_offset FROM chunks c "
                "JOIN files f ON f.file_path = c.file_path "
                f"WHERE f.deleted = 0 AND c.chunk_id IN ({placeholders})",
                tuple(batch),
            ).fetchall()
            ranges.update({
                str(row[0]): ChunkSourceRange(
                    chunk_id=row[0],
                    file_path=row[1],
                    start=row[2],
                    end=row[3],
                )
                for row in rows
            })
        return [
            ranges[chunk_id] for chunk_id in chunk_ids if chunk_id in ranges
        ]

    def get_bm25_corpus_stats(self) -> tuple[int, int]:
        """Return active chunk count and total normalized token count.

        Returns:
            Number of active chunks and their combined token length.
        """
        if self.__bm25_corpus_stats is None:
            row = self.__db.execute(
                "SELECT COUNT(*), COALESCE(SUM(CASE "
                "WHEN c.search_text = '' THEN 0 "
                "ELSE LENGTH(c.search_text) - "
                "LENGTH(REPLACE(c.search_text, ' ', '')) + 1 END), 0) "
                "FROM chunks c JOIN files f ON f.file_path = c.file_path "
                "WHERE f.deleted = 0"
            ).fetchone()
            self.__bm25_corpus_stats = (
                0 if row is None else int(row[0]),
                0 if row is None else int(row[1]),
            )
        return self.__bm25_corpus_stats

    def get_database_version(self) -> str:
        """Return the persistent revision for indexed search data.

        Returns:
            Current database revision as a string.
        """
        row = self.__db.execute(
            "SELECT revision FROM database_state WHERE id = 1"
        ).fetchone()
        if row is None:
            raise RuntimeError("Database revision state is missing")
        return str(row[0])

    def close(self) -> None:
        """Close the SQLite connection.

        Returns:
            None.
        """
        self.__db.close()

    def __load_vector_extension(self) -> None:
        """Load sqlite-vec and disable extension loading immediately."""
        self.__db.enable_load_extension(True)
        try:
            sqlite_vec.load(self.__db)
        finally:
            self.__db.enable_load_extension(False)

    def __create_tables(self) -> None:
        """Create the source, chunk, and vector tables if needed."""
        self.__db.executescript(
            """
            CREATE TABLE IF NOT EXISTS files (
                file_path TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                modified_timestamp REAL NOT NULL,
                needs_index INTEGER NOT NULL DEFAULT 1,
                deleted INTEGER NOT NULL DEFAULT 0,
                embeddings_indexed INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS database_state (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_type TEXT NOT NULL,
                chunk_number INTEGER NOT NULL,
                start_offset INTEGER NOT NULL,
                end_offset INTEGER NOT NULL,
                chunk_type TEXT NOT NULL,
                parent_id INTEGER,
                search_text TEXT NOT NULL,
                raw_content TEXT NOT NULL,
                UNIQUE(file_path, chunk_number),
                FOREIGN KEY(file_path) REFERENCES files(file_path)
                    ON DELETE CASCADE
            );
            CREATE TABLE IF NOT EXISTS chunk_embedding_map (
                embedding_id INTEGER PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                segment_index INTEGER NOT NULL,
                UNIQUE(chunk_id, segment_index),
                FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
                    ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_file_path
                ON chunks(file_path);
            """
        )
        self.__ensure_embedding_state_column()
        self.__db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors USING vec0("
            f"embedding float[{EMBEDDING_DIMENSION}] "
            "distance_metric=cosine)"
        )
        self.__db.execute(
            "INSERT OR IGNORE INTO database_state(id, revision) VALUES (1, 0)"
        )
        self.__db.commit()

    def __increment_revision(self) -> None:
        """Increment the database revision inside the caller's transaction."""
        self.__db.execute(
            "UPDATE database_state SET revision = revision + 1 WHERE id = 1"
        )
        self.__bm25_corpus_stats = None

    def __ensure_embedding_state_column(self) -> None:
        """Add embedding completion state to databases from earlier runs."""
        columns = {
            row[1] for row in self.__db.execute("PRAGMA table_info(files)")
        }
        if "embeddings_indexed" not in columns:
            self.__db.execute(
                "ALTER TABLE files ADD COLUMN embeddings_indexed "
                "INTEGER NOT NULL DEFAULT 0"
            )

    def __validate_file_data(
            self,
            chunks: Sequence[Chunk],
            chunk_ids: Sequence[str],
            embeddings: Sequence[Sequence[Sequence[float]]] | None,
            ) -> Sequence[Sequence[Sequence[float]]] | None:
        """Validate counts and vector dimensions before a transaction."""
        if len(chunks) != len(chunk_ids):
            raise ValueError("Every chunk must have one stable identifier")
        if embeddings is None:
            return None
        if len(chunks) != len(embeddings):
            raise ValueError("Every chunk must have one embedding group")
        for group in embeddings:
            for vector in group:
                if len(vector) != EMBEDDING_DIMENSION:
                    raise ValueError(
                        f"Embeddings must have {EMBEDDING_DIMENSION} values"
                    )
        return embeddings

    def __delete_file_vectors(self, file_path: str) -> None:
        """Delete vec0 rows before replacing a file's chunk records."""
        rows = self.__db.execute(
            "SELECT m.embedding_id FROM chunk_embedding_map m "
            "JOIN chunks c ON c.chunk_id = m.chunk_id "
            "WHERE c.file_path = ?",
            (file_path,),
        ).fetchall()
        self.__db.executemany(
            "DELETE FROM chunk_vectors WHERE rowid = ?", rows
        )

    def __insert_chunk(
            self,
            file_path: str,
            file_type: str,
            source: str,
            chunk: Chunk,
            chunk_id: str,
            search_text: str,
            ) -> None:
        """Persist one chunk and its original source range."""
        self.__db.execute(
            "INSERT INTO chunks(chunk_id, file_path, file_type, chunk_number, "
            "start_offset, end_offset, chunk_type, parent_id, search_text, "
            "raw_content) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                chunk_id,
                file_path,
                file_type,
                chunk.id,
                chunk.start,
                chunk.end,
                chunk.chunk_type.value,
                chunk.parent_id,
                search_text,
                source[chunk.start:chunk.end],
            ),
        )

    def __insert_vectors(
            self, chunk_id: str, vectors: Sequence[Sequence[float]]
            ) -> None:
        """Persist the vectors associated with one chunk."""
        for segment_index, vector in enumerate(vectors):
            cursor = self.__db.execute(
                "INSERT INTO chunk_embedding_map(chunk_id, segment_index) "
                "VALUES (?, ?)",
                (chunk_id, segment_index),
            )
            embedding_id = cursor.lastrowid
            if embedding_id is None:
                raise RuntimeError("Could not allocate an embedding ID")
            self.__db.execute(
                "INSERT INTO chunk_vectors(rowid, embedding) VALUES (?, ?)",
                (embedding_id, sqlite_vec.serialize_float32(list(vector))),
            )
