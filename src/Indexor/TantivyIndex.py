"""Write chunk documents to the Tantivy lexical index."""

from pathlib import Path
from typing import Iterable

import tantivy

from Database.Database import PendingFile

TANTIVY_HEAP_SIZE = 50_000_000


class TantivyIndex:
    """Manage Tantivy schema, analyzer, and incremental document writes."""

    def __init__(self, index_path: Path) -> None:
        """Open or create the index at ``index_path``.

        Args:
            index_path: Directory used for Tantivy index segments.
        """
        index_path.mkdir(parents=True, exist_ok=True)
        if tantivy.Index.exists(str(index_path)):
            self.__index = tantivy.Index.open(str(index_path))
        else:
            self.__index = tantivy.Index(
                self.__create_schema(), path=str(index_path)
            )
        analyzer = (
            tantivy.TextAnalyzerBuilder(tantivy.Tokenizer.whitespace())
            .filter(tantivy.Filter.lowercase())
            .build()
        )
        self.__index.register_tokenizer("code_ws", analyzer)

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

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Return ranked chunk identifiers for a lexical query.

        Args:
            query: User request to search for.
            top_k: Maximum number of chunks to return.

        Returns:
            Chunk identifiers paired with their Tantivy relevance scores.
        """
        if top_k <= 0 or not query.strip():
            return []
        print("tantivy index")
        self.__index.reload()
        parsed_query, _errors = self.__index.parse_query_lenient(
            query, ["tokens"]
        )
        searcher = self.__index.searcher()
        print("tantivy index end")
        result = searcher.search(parsed_query, limit=top_k)
        matches: list[tuple[str, float]] = []
        for score, address in result.hits:
            document = searcher.doc(address)
            chunk_id = document.get_first("chunk_id")
            if isinstance(chunk_id, str):
                matches.append((chunk_id, float(score)))
        return matches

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
            "tokens", stored=False, tokenizer_name="code_ws"
        )
        return schema_builder.build()
