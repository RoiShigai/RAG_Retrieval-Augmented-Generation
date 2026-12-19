"""Synchronize and search chunk documents in the Tantivy lexical index."""

from collections import Counter
import math
from pathlib import Path
import shutil
import time
from typing import Iterable

import tantivy

from Chunker.Tokenizer.TokenNormalizer import tokenize_text
from Database.Database import Database, PendingFile

TANTIVY_HEAP_SIZE = 50_000_000
TANTIVY_SCHEMA_VERSION = "2"
SCHEMA_VERSION_FILE = "rag_schema_version"
BM25_K1 = 0.35
BM25_B = 0.25
NON_STOPWORD_BOOST = 3.5
BM25_CANDIDATE_LIMIT = 500
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for",
    "from", "in", "is", "it", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "with",
}


class TantivyIndex:
    """Manage Tantivy schema, incremental writes, and lexical search."""

    def __init__(self, index_path: Path) -> None:
        """Open or create the index at ``index_path``.

        Args:
            index_path: Directory used for Tantivy index segments.
        """
        self.__index_path = index_path
        index_path.mkdir(parents=True, exist_ok=True)
        index_exists = tantivy.Index.exists(str(index_path))
        if index_exists:
            self.__index = tantivy.Index.open(str(index_path))
        else:
            self.__index = self.__create_index()
        self.__version_path = index_path / SCHEMA_VERSION_FILE
        self.__needs_rebuild = (
            not index_exists
            or self.__read_schema_version() != TANTIVY_SCHEMA_VERSION
        )
        self.__register_tokenizer()
        self.__start = time.perf_counter()

    @property
    def requires_rebuild(self) -> bool:
        """Return whether the index must be rebuilt for the current schema."""
        return self.__needs_rebuild

    def rebuild(self) -> None:
        """Replace the derived Tantivy index with the current schema."""
        if self.__index_path.exists():
            shutil.rmtree(self.__index_path)
        self.__index_path.mkdir(parents=True, exist_ok=True)
        self.__index = self.__create_index()
        self.__needs_rebuild = True
        self.__register_tokenizer()

    def mark_schema_current(self) -> None:
        """Record that synchronization completed with the current schema."""
        temporary_path = self.__version_path.with_suffix(".tmp")
        temporary_path.write_text(TANTIVY_SCHEMA_VERSION, encoding="utf-8")
        temporary_path.replace(self.__version_path)
        self.__needs_rebuild = False

    def __create_index(self) -> tantivy.Index:
        """Create a fresh index using the current schema."""
        return tantivy.Index(
            self.__create_schema(), path=str(self.__index_path)
        )

    def __register_tokenizer(self) -> None:
        """Register the whitespace-lowercase analyzer for chunk tokens."""
        analyzer = (
            tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.whitespace())
            .filter(tantivy.Filter.lowercase())
            .build()
        )
        self.__index.register_tokenizer("code_ws", analyzer)

    def __read_schema_version(self) -> str | None:
        """Read the schema marker when one exists."""
        try:
            return self.__version_path.read_text(encoding="utf-8").strip()
        except OSError:
            return None

    def synchronize(self, pending_files: Iterable[PendingFile]) -> bool:
        """Replace Tantivy documents for files pending synchronization.

        Args:
            pending_files: Changed or deleted SQLite file records.

        Returns:
            ``True`` if the Tantivy writer was committed.
        """
        writer = self.__index.writer(
            heap_size=TANTIVY_HEAP_SIZE, num_threads=1
        )
        has_changes = False
        for pending_file in pending_files:
            has_changes = True
            writer.delete_documents_by_term("doc_path", pending_file.file_path)
            if pending_file.deleted:
                continue
            for chunk in pending_file.chunks:
                writer.add_document(tantivy.Document(
                    chunk_id=chunk.chunk_id,
                    doc_path=chunk.file_path,
                    file_type=chunk.file_type,
                    chunk_type=chunk.chunk_type,
                    tokens=chunk.search_text,
                ))
        if has_changes:
            writer.commit()
        else:
            writer.rollback()
        return has_changes

    def search(
            self,
            query: str,
            top_k: int,
            database: Database,
            ) -> list[tuple[str, float]]:
        """Return chunks ranked with the previous BM25 scoring rules.

        Args:
            query: User request to search for.
            top_k: Maximum number of chunks to return.
            database: SQLite database containing normalized chunk tokens.

        Returns:
            Chunk identifiers paired with their BM25 scores.
        """
        if top_k <= 0 or not query.strip():
            return []
        if self.__needs_rebuild:
            raise RuntimeError(
                "Tantivy schema needs rebuilding; run RAG.index() first"
            )
        query_terms = list(dict.fromkeys(tokenize_text(query)))
        if not query_terms:
            return []
        self.__index.reload()
        searcher = self.__index.searcher()
        print(
            f"{round(time.perf_counter() - self.__start, 2)}: "
            "start bm25 corpus"
        )
        chunk_count, total_token_length = database.get_bm25_corpus_stats()
        print(
            f"{round(time.perf_counter() - self.__start, 2)}: "
            "end bm25 corpus"
        )
        if chunk_count == 0 or total_token_length == 0:
            return []
        term_queries = [
            tantivy.Query.boost_query(
                tantivy.Query.term_query(
                    self.__index.schema, "tokens", term
                ),
                1.0 if term in STOPWORDS else NON_STOPWORD_BOOST,
            )
            for term in query_terms
        ]
        query_object = tantivy.Query.or_should_match(*term_queries)
        candidate_limit = min(
            searcher.num_docs, max(top_k, BM25_CANDIDATE_LIMIT)
        )
        result = searcher.search(query_object, limit=candidate_limit)
        document_frequencies = {
            term: searcher.doc_freq("tokens", term)
            for term in query_terms
        }
        candidates: list[tuple[str, str]] = []
        for _tantivy_score, address in result.hits:
            document = searcher.doc(address)
            chunk_id = document.get_first("chunk_id")
            search_text = document.get_first("tokens")
            if isinstance(chunk_id, str) and isinstance(search_text, str):
                candidates.append((chunk_id, search_text))
        average_length = total_token_length / chunk_count
        matches = [
            (
                chunk_id,
                self.__score_chunk(
                    search_text,
                    query_terms,
                    document_frequencies,
                    chunk_count,
                    average_length,
                ),
            )
            for chunk_id, search_text in candidates
        ]
        ranked = sorted(
            matches, key=lambda match: match[1], reverse=True
        )
        return ranked[:top_k]

    @staticmethod
    def __score_chunk(
            search_text: str,
            query_terms: list[str],
            document_frequencies: dict[str, int],
            chunk_count: int,
            average_length: float,
            ) -> float:
        """Apply the legacy BM25 formula to one Tantivy candidate."""
        frequencies = Counter(search_text.split())
        document_length = sum(frequencies.values())
        score = 0.0
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            document_frequency = document_frequencies[term]
            if term_frequency == 0 or document_frequency == 0:
                continue
            inverse_frequency = math.log(
                1.0 + (chunk_count - document_frequency + 0.5) /
                (document_frequency + 0.5)
            )
            denominator = term_frequency + BM25_K1 * (
                1.0 - BM25_B + BM25_B * (
                    document_length / average_length
                )
            )
            boost = (
                1.0 if term in STOPWORDS else NON_STOPWORD_BOOST
            )
            score += inverse_frequency * (
                term_frequency * (BM25_K1 + 1.0) / denominator
            ) * boost
        return score

    @staticmethod
    def __create_schema() -> tantivy.Schema:
        """Build stored identifiers and the chunk text field."""
        schema_builder = tantivy.SchemaBuilder()
        schema_builder.add_text_field(
            "chunk_id", stored=True, tokenizer_name="raw"
        )
        schema_builder.add_text_field(
            "doc_path", stored=True, tokenizer_name="raw"
        )
        schema_builder.add_text_field(
            "file_type", stored=True, tokenizer_name="raw"
        )
        schema_builder.add_text_field(
            "chunk_type", stored=False, tokenizer_name="raw"
        )
        schema_builder.add_text_field(
            "tokens", stored=True, tokenizer_name="code_ws"
        )
        return schema_builder.build()
