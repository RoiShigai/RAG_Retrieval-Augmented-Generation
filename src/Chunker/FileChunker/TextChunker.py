import re
from pathlib import Path
from typing import List

from ..Chunk import Chunk, ChunkType, IdGenerator
from ..RangeSplitter import DEFAULT_OVERLAP_RATIO, calculate_overlap
from ..Tokenizer.TextTokenizer import TextTokenizer
from ..Tokenizer.TokenNormalizer import tokenize_text
from .FileChunker import FileChunker


class TextChunker(FileChunker):
    """Chunk plain-text files while preserving paragraph and sentence units."""

    __SENTENCE_BOUNDARY = re.compile(r"[.!?][\"')\]]*\s+")
    __WHITESPACE_BOUNDARY = re.compile(r"\s+")

    def __init__(
            self,
            chunk_size: int,
            id_generator: IdGenerator,
            overlap_ratio: float = DEFAULT_OVERLAP_RATIO,
            ) -> None:
        """Create a chunker with a maximum source-character size.

        Args:
            chunk_size: Maximum number of source characters per chunk.
            id_generator: Shared generator used to assign chunk identifiers.
            overlap_ratio: Fraction of each chunk shared with its successor.

        Raises:
            ValueError: If ``chunk_size`` is not positive.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        self.__id_generator = id_generator
        self.__max_chunk_size = chunk_size
        self.__overlap = calculate_overlap(chunk_size, overlap_ratio)
        self.__tokenizer = TextTokenizer()

    def chunk(self, path: Path) -> List[Chunk]:
        """Read and chunk a UTF-8 text file.

        Args:
            path: Path to the text file.

        Returns:
            Chunks covering the file's non-whitespace content.
        """
        source = path.read_text(encoding="utf-8")
        if not self.__tokenizer.parse(source):
            return []
        return [
            self.__create_chunk(path, source, start, end)
            for start, end in self.__split_range(source, 0, len(source))
        ]

    def __split_range(
            self, source: str, start: int, end: int
            ) -> List[tuple[int, int]]:
        """Return bounded ranges, preferring sentence ends and whitespace."""
        ranges: List[tuple[int, int]] = []
        current = start
        while current < end:
            if end - current <= self.__max_chunk_size:
                boundary = end
            else:
                limit = current + self.__max_chunk_size
                boundary = self.__find_boundary(source, current, limit)
            ranges.append((current, boundary))
            if boundary == end:
                break
            current = self.__next_start(source, current, boundary)
        return ranges

    def __next_start(self, source: str, start: int, end: int) -> int:
        """Choose an overlapped start near a sentence or word boundary."""
        if self.__overlap == 0:
            return end

        target = max(start + 1, end - self.__overlap)
        sentence_start = self.__sentence_start(source, target, end)
        if sentence_start is not None:
            return sentence_start

        word_start = target
        while word_start > start and not source[word_start - 1].isspace():
            word_start -= 1
        if word_start == start and not source[start].isspace():
            return end
        return max(start + 1, word_start)

    def __sentence_start(
            self, source: str, target: int, end: int
            ) -> int | None:
        """Return a sentence boundary inside the overlap window, if present."""
        for match in self.__SENTENCE_BOUNDARY.finditer(source, target, end):
            if match.end() < end:
                return match.end()
        return None

    def __find_boundary(self, source: str, start: int, limit: int) -> int:
        """Choose the best available boundary no later than the size limit."""
        sentence_end = start
        for match in self.__SENTENCE_BOUNDARY.finditer(source, start, limit):
            sentence_end = match.end()
        if sentence_end > start:
            return sentence_end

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
