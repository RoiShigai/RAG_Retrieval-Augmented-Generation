import re
from pathlib import Path
from typing import List

from ..Chunk import Chunk, ChunkType, IdGenerator
from ..Tokenizer.TextTokenizer import TextSection, TextTokenizer
from ..Tokenizer.TokenNormalizer import tokenize_text
from .FileChunker import FileChunker


class TextChunker(FileChunker):
    """Chunk plain-text files while preserving paragraph and sentence units."""

    __SENTENCE_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+")
    __SENTENCE_TERMINATOR = re.compile(r"[.!?][\"')\]]*$")
    __WHITESPACE_BOUNDARY = re.compile(r"\s+")

    def __init__(self, chunk_size: int, id_generator: IdGenerator) -> None:
        """Create a chunker with a maximum source-character size.

        Args:
            chunk_size: Maximum number of source characters per chunk.
            id_generator: Shared generator used to assign chunk identifiers.

        Raises:
            ValueError: If ``chunk_size`` is not positive.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        self.__id_generator = id_generator
        self.__max_chunk_size = chunk_size
        self.__tokenizer = TextTokenizer()

    def chunk(self, path: Path) -> List[Chunk]:
        """Read and chunk a UTF-8 text file.

        Args:
            path: Path to the text file.

        Returns:
            Chunks covering the file's non-whitespace content.
        """
        source = path.read_text(encoding="utf-8")
        sections = self.__tokenizer.parse(source)
        chunks: List[Chunk] = []
        pending_start: int | None = None
        pending_end = 0

        for section in sections:
            if self.__is_oversized(section):
                if pending_start is not None:
                    chunks.append(self.__create_chunk(
                        path, source, pending_start, pending_end
                    ))
                    pending_start = None
                chunks.extend(self.__chunk_oversized_section(
                    path, source, section
                ))
                continue

            if pending_start is None:
                pending_start = section.start
                pending_end = section.end
            elif section.end - pending_start <= self.__max_chunk_size:
                pending_end = section.end
            else:
                chunks.append(self.__create_chunk(
                    path, source, pending_start, pending_end
                ))
                pending_start = section.start
                pending_end = section.end

        if pending_start is not None:
            chunks.append(self.__create_chunk(
                path, source, pending_start, pending_end
            ))
        return chunks

    def __is_oversized(self, section: TextSection) -> bool:
        """Return whether a section exceeds the configured character limit."""
        return section.end - section.start > self.__max_chunk_size

    def __chunk_oversized_section(
            self, path: Path, source: str, section: TextSection
            ) -> List[Chunk]:
        """Split an oversized section at sentence or whitespace boundaries."""
        return [
            self.__create_chunk(path, source, start, end)
            for start, end in self.__split_range(
                source, section.start, section.end
            )
        ]

    def __split_range(
            self, source: str, start: int, end: int
            ) -> List[tuple[int, int]]:
        """Return bounded ranges, preferring sentence ends and whitespace."""
        ranges: List[tuple[int, int]] = []
        current = start
        while current < end:
            limit = min(current + self.__max_chunk_size, end)
            boundary = self.__find_boundary(source, current, limit)
            ranges.append((current, boundary))
            current = boundary
        return ranges

    def __find_boundary(self, source: str, start: int, limit: int) -> int:
        """Choose the best available boundary no later than the size limit."""
        sentence_end = start
        for match in self.__SENTENCE_BOUNDARY.finditer(source, start, limit):
            sentence_end = match.end()
        if sentence_end > start:
            return sentence_end
        if limit == len(source) and self.__SENTENCE_TERMINATOR.search(
                source, start, limit):
            return limit

        whitespace_end = start
        for match in self.__WHITESPACE_BOUNDARY.finditer(
                source, start, limit):
            if match.end() > start:
                whitespace_end = match.end()
        if whitespace_end > start:
            return whitespace_end
        return limit

    def __create_chunk(
            self, path: Path, source: str, start: int, end: int) -> Chunk:
        """Create a text chunk with filename and text-kind context tokens."""
        tokens = self.__tokenizer.tokenize_range(source, start, end)
        context_tokens = [*tokenize_text(path.name), "text"]
        for token in context_tokens:
            if token not in tokens:
                tokens.append(token)
        return Chunk(
            id=self.__id_generator.next(),
            file_path=path,
            start=start,
            end=end,
            chunk_type=ChunkType.TEXT_SECTION,
            parent_id=None,
            tokens=tokens,
        )
